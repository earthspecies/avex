"""Perch-2.0-style multi-head EfficientNet (arXiv 2508.04665).

One EfficientNet backbone feeds several classification heads:

* ``species``   - linear head on the mean embedding (the "student" in self-distillation)
* ``proto``     - prototype-learning head on the *spatial* embedding (several prototypes per
                  species, max over space and over the class's prototypes). A stop-gradient
                  keeps its loss out of the backbone, as in the paper.
* ``source``    - self-supervised source-prediction head: a rank-``source_rank`` linear
                  classifier over the training recordings.
* ``audioset``, ``calltype``, ``lifestage`` - extra linear heads (our additions); their
                  losses are masked per sample by the training strategy.

Without ``head_sizes`` the model is a plain feature-map backbone, so a trained checkpoint
(``model.features.*`` keys) loads into the ordinary ``efficientnet`` model for evaluation.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from avex.configs import AudioConfig
from avex.models.efficientnet import Model as EfficientNet

logger = logging.getLogger(__name__)

LINEAR_HEADS = ("species", "audioset", "calltype", "lifestage", "fine")


class Model(EfficientNet):
    """EfficientNet backbone with Perch-2.0-style heads.

    Parameters
    ----------
    num_classes : int | None
        Unused (kept for factory compatibility); head sizes come from ``head_sizes``.
    pretrained : bool
        Initialise the backbone from ImageNet weights.
    device : str
        Device for the model.
    audio_config : AudioConfig | None
        Front-end configuration (use ``representation: perch_log_mel``).
    return_features_only : bool
        Ignored when ``head_sizes`` is given; otherwise the model returns the feature map.
    efficientnet_variant : str
        ``b0``, ``b1`` or ``b3`` (Perch 2.0 uses B3).
    head_sizes : dict[str, int] | None
        Number of classes for each of ``species``, ``audioset``, ``calltype``, ``lifestage``.
        Heads with size 0 or missing are not built.
    num_sources : int
        Number of source recordings for the source-prediction head (0 disables it).
    num_prototypes : int
        Prototypes per species for the prototype head (0 disables it).
    source_rank : int
        Rank of the low-rank source-prediction projection.
    dropout : float
        Dropout applied to the mean embedding before the linear heads.
    proto_scale_init : float
        Initial value of the learnable scale applied to the cosine prototype activations.
    compile_backbone : bool
        Run the feature extractor through ``torch.compile`` (training speed only).
    species_bias_init : float | None
        Initial bias of the species and prototype heads (used for BCE training).
    """

    def __init__(
        self,
        num_classes: Optional[int] = None,
        pretrained: bool = True,
        device: str = "cuda",
        audio_config: Optional[AudioConfig] = None,
        return_features_only: bool = True,
        efficientnet_variant: str = "b3",
        head_sizes: Optional[Dict[str, int]] = None,
        num_sources: int = 0,
        num_prototypes: int = 4,
        source_rank: int = 512,
        dropout: float = 0.0,
        proto_scale_init: float = 20.0,
        compile_backbone: bool = False,
        species_bias_init: Optional[float] = None,
        specaug: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(
            num_classes=None,
            pretrained=pretrained,
            device=device,
            audio_config=audio_config,
            return_features_only=True,
            efficientnet_variant=efficientnet_variant,
        )
        # The ImageNet classifier is never used.
        self.model.classifier = nn.Identity()
        self.feat_dim: int = self.model.features[-1][0].out_channels

        # SpecAugment on the log-mel input (training only): {"freq_p", "freq_max", "time_p",
        # "time_max", "n_time"}; masked cells are set to the example's minimum.
        self.specaug = dict(specaug) if specaug else None

        self.head_sizes = {k: int(v) for k, v in (head_sizes or {}).items() if v and int(v) > 0}
        unknown = set(self.head_sizes) - set(LINEAR_HEADS)
        if unknown:
            raise ValueError(f"Unknown heads {sorted(unknown)}; expected a subset of {LINEAR_HEADS}")
        self.num_sources = int(num_sources)
        self.num_prototypes = int(num_prototypes)
        self.has_heads = bool(self.head_sizes) or self.num_sources > 0

        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({name: nn.Linear(self.feat_dim, n) for name, n in self.head_sizes.items()})

        n_species = self.head_sizes.get("species", 0)
        self.has_proto = n_species > 0 and self.num_prototypes > 0
        if self.has_proto:
            self.prototypes = nn.Parameter(torch.randn(n_species * self.num_prototypes, self.feat_dim) * 0.02)
            self.proto_bias = nn.Parameter(torch.zeros(n_species))
            self.proto_log_scale = nn.Parameter(torch.tensor(math.log(proto_scale_init)))

        # Sigmoid/BCE species heads start from the class prior (bias = -log(n_classes)) so that the
        # summed loss over thousands of classes does not swamp the other heads at initialisation.
        if species_bias_init is not None and n_species > 0:
            nn.init.constant_(self.heads["species"].bias, float(species_bias_init))
            if self.has_proto:
                nn.init.constant_(self.proto_bias, float(species_bias_init))

        if self.num_sources > 0:
            self.source_proj = nn.Linear(self.feat_dim, source_rank, bias=False)
            self.source_out = nn.Linear(source_rank, self.num_sources)

        self.to(self.device)
        # channels-last convolutions are markedly faster for EfficientNet under mixed precision;
        # weights and outputs are unchanged.
        self.model = self.model.to(memory_format=torch.channels_last)
        # Optional torch.compile of the feature extractor (~20% faster steps on an H100). The
        # compiled callable is kept OUT of the module tree so state_dict keys are unchanged.
        self._compiled_features = None
        if compile_backbone:
            try:
                object.__setattr__(self, "_compiled_features", torch.compile(self.model.features))
                logger.info("Backbone feature extractor will be compiled with torch.compile")
            except Exception as exc:  # noqa: BLE001
                logger.warning("torch.compile unavailable (%s); running the backbone uncompiled", exc)
        if self.has_heads:
            n_head = sum(p.numel() for n, p in self.named_parameters() if not n.startswith("model."))
            logger.info(
                "Multi-head EfficientNet-%s: feat_dim=%d heads=%s prototypes/class=%d sources=%d (head params: %.1fM)",
                efficientnet_variant,
                self.feat_dim,
                self.head_sizes,
                self.num_prototypes if self.has_proto else 0,
                self.num_sources,
                n_head / 1e6,
            )

    # ------------------------------------------------------------------ #
    def prototype_logits(self, feats: torch.Tensor) -> torch.Tensor:
        """Prototype-head logits from a spatial feature map.

        Parameters
        ----------
        feats : torch.Tensor
            Feature map (B, C, F, T). Detach it first to stop gradients into the backbone.

        Returns
        -------
        torch.Tensor
            Logits (B, n_species): scaled max cosine activation over space and prototypes.
        """
        z = F.normalize(feats.float(), dim=1)
        protos = F.normalize(self.prototypes.float(), dim=1)
        sim = F.conv2d(z, protos[:, :, None, None])  # (B, n_species * P, F, T)
        sim = sim.amax(dim=(2, 3))  # max over space
        sim = sim.view(sim.size(0), -1, self.num_prototypes).amax(dim=2)  # max over prototypes
        return sim * self.proto_log_scale.exp() + self.proto_bias

    def _spec_augment(self, spec: torch.Tensor) -> torch.Tensor:
        """Mask one frequency band and ``n_time`` time bands per example (each with its probability).

        Returns
        -------
        torch.Tensor
            The masked spectrogram batch (B, 3, F, T).
        """
        cfg = self.specaug
        b, _, n_f, n_t = spec.shape
        dev = spec.device
        floor = spec.amin(dim=(1, 2, 3), keepdim=True)
        mask = torch.zeros(b, 1, n_f, n_t, dtype=torch.bool, device=dev)
        f_max, t_max = int(cfg.get("freq_max", 10)), int(cfg.get("time_max", 10))
        if cfg.get("freq_p", 0) > 0 and f_max > 0:
            width = torch.randint(0, f_max + 1, (b, 1), device=dev)
            start = (torch.rand(b, 1, device=dev) * (n_f - width).clamp_min(1)).long()
            on = torch.rand(b, 1, device=dev) < float(cfg["freq_p"])
            bins = torch.arange(n_f, device=dev).unsqueeze(0)
            mask |= (((bins >= start) & (bins < start + width)) & on)[:, None, :, None]
        for _ in range(int(cfg.get("n_time", 2))):
            if cfg.get("time_p", 0) > 0 and t_max > 0:
                width = torch.randint(0, t_max + 1, (b, 1), device=dev)
                start = (torch.rand(b, 1, device=dev) * (n_t - width).clamp_min(1)).long()
                on = torch.rand(b, 1, device=dev) < float(cfg["time_p"])
                frames = torch.arange(n_t, device=dev).unsqueeze(0)
                mask |= (((frames >= start) & (frames < start + width)) & on)[:, None, None, :]
        return torch.where(mask, floor, spec)

    def orthogonality_loss(self) -> torch.Tensor:
        """Push each class's prototypes apart: mean squared off-identity Gram entries.

        Returns
        -------
        torch.Tensor
            Scalar loss (0 if the prototype head is disabled).
        """
        if not self.has_proto:
            return torch.zeros((), device=next(self.parameters()).device)
        p = F.normalize(self.prototypes.float(), dim=1).view(-1, self.num_prototypes, self.feat_dim)
        gram = torch.bmm(p, p.transpose(1, 2))
        eye = torch.eye(self.num_prototypes, device=gram.device).unsqueeze(0)
        return ((gram - eye) ** 2).sum(dim=(1, 2)).mean()

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run the backbone and, if heads are configured, every head.

        Parameters
        ----------
        x : torch.Tensor
            Waveforms (B, T).
        padding_mask : torch.Tensor | None
            Unused (kept for API compatibility).

        Returns
        -------
        torch.Tensor | dict[str, torch.Tensor]
            The feature map (B, C, F, T) for a head-less model; otherwise a dict with
            ``embedding`` (B, C) and one logits tensor per head.
        """
        if not self.has_heads:
            return super().forward(x, padding_mask)  # (B, C, F, T)

        spec = self.process_audio(x)
        if self.training and self.specaug:
            spec = self._spec_augment(spec)
        spec = spec.contiguous(memory_format=torch.channels_last)
        if self.gradient_checkpointing and self.training:
            feats = self._checkpointed_features(spec)
        elif self._compiled_features is not None:
            feats = self._compiled_features(spec)  # (B, C, F, T)
        else:
            feats = self.model.features(spec)  # (B, C, F, T)

        emb = feats.mean(dim=(2, 3))
        z = self.dropout(emb)
        out: Dict[str, torch.Tensor] = {"embedding": emb}
        for name, head in self.heads.items():
            out[name] = head(z)
        if self.has_proto:
            out["proto"] = self.prototype_logits(feats.detach())
        if self.num_sources > 0:
            out["source"] = self.source_out(self.source_proj(z))
        return out
