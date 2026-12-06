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
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from avex.configs import AudioConfig
from avex.models.efficientnet import Model as EfficientNet

logger = logging.getLogger(__name__)

LINEAR_HEADS = ("species", "audioset", "calltype", "lifestage", "fine")


class ReconDecoder(nn.Module):
    """Light decoder from one or more backbone stages back to the (1, F, T) log-mel.

    Each tapped stage is projected to ``hidden`` channels (1x1 conv), upsampled to the finest
    tapped resolution and summed; a GELU / 3x3 conv / GELU / 1x1 conv block predicts
    ``stride**2`` values per cell, which a pixel shuffle puts back on the spectrogram grid.
    """

    def __init__(self, in_chs: List[int], strides: List[int], hidden: int = 256) -> None:
        super().__init__()
        self.out_stride = int(min(strides))
        self.lat = nn.ModuleList([nn.Conv2d(c, hidden, 1) for c in in_chs])
        self.body = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, self.out_stride * self.out_stride, 1),
        )
        self.shuffle = nn.PixelShuffle(self.out_stride)

    def forward(self, taps: List[torch.Tensor], n_f: int, n_t: int) -> torch.Tensor:
        """Decode tapped feature maps (finest first) to a (B, 1, n_f, n_t) spectrogram (float32).

        Returns
        -------
        torch.Tensor
            Predicted log-mel (B, 1, n_f, n_t).
        """
        size = taps[0].shape[-2:]
        x = None
        for f, lat in zip(taps, self.lat, strict=True):
            y = lat(f)
            if y.shape[-2:] != size:
                y = F.interpolate(y, size=size, mode="nearest")
            x = y if x is None else x + y
        y = self.shuffle(self.body(x)).float()
        if y.size(-2) < n_f or y.size(-1) < n_t:
            y = F.pad(y, (0, max(0, n_t - y.size(-1)), 0, max(0, n_f - y.size(-2))))
        return y[..., :n_f, :n_t]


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
        contrast_dim: int = 0,
        recon: Optional[Dict[str, Any]] = None,
        species_pool: str = "mean",
        kd_proj_dim: int = 0,
        compile_mode: Optional[str] = None,
        species_pooled_head: bool = False,
        species_pooled_proj: Optional[List[int]] = None,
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
        # "mean": species head on the mean embedding (default); "lme": per-position logits, log-mean-exp.
        self.species_pool = str(species_pool or "mean")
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

        # Optional SECOND species head on the mean-pooled embedding (multihead.species_pooled_head; default off).
        # With species_pool "lme" the main species loss reaches the backbone through single positions only, so the
        # mean-pooled vector served as "the embedding" is not a training target of the species loss; this head makes
        # it one (as in Perch 2.0, whose species head reads the pooled embedding). Output key: "species_pooled".
        if species_pooled_head and n_species > 0:
            # Optional disposable projector between the embedding and the pooled classifier
            # (multihead.species_pooled_proj: [2048, 512]; SL-MLP / t-ReX): Linear-BN-ReLU per hidden width, then
            # the classifier. The served embedding stays the pooled backbone feature.
            if species_pooled_proj:
                layers: List[nn.Module] = []
                d = self.feat_dim
                for h in species_pooled_proj:
                    layers += [nn.Linear(d, int(h)), nn.BatchNorm1d(int(h)), nn.ReLU(inplace=True)]
                    d = int(h)
                layers.append(nn.Linear(d, n_species))
                self.species_pooled = nn.Sequential(*layers)
            else:
                self.species_pooled = nn.Linear(self.feat_dim, n_species)

        if self.num_sources > 0:
            self.source_proj = nn.Linear(self.feat_dim, source_rank, bias=False)
            self.source_out = nn.Linear(source_rank, self.num_sources)

        # Optional projection head for the same-recording contrastive loss: the contrastive objective acts on
        # this projection, not on the embedding itself (which it otherwise turns into a recording-ID code).
        if contrast_dim and contrast_dim > 0:
            self.contrast_proj = nn.Sequential(
                nn.Linear(self.feat_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, int(contrast_dim))
            )

        # Optional linear projection of the embedding onto a teacher's embedding space, used only by the
        # teacher->student embedding-distillation loss (multihead.kd.proj_dim, kd.embed: cos); not used at inference.
        if kd_proj_dim and kd_proj_dim > 0:
            self.kd_proj = nn.Linear(self.feat_dim, int(kd_proj_dim))

        # Optional masked log-mel reconstruction (MAE-style, see ReconDecoder); built only when the
        # ``multihead.recon`` block is given with a mode other than "off".
        self.recon_cfg = dict(recon) if recon else None
        if self.recon_cfg is not None and str(self.recon_cfg.get("mode", "same")) == "off":
            self.recon_cfg = None
        self.recon_taps: List[int] = []
        if self.recon_cfg is not None:
            n_stage = len(self.model.features)
            taps = self.recon_cfg.get("tap", [-1])
            taps = [taps] if isinstance(taps, int) else list(taps)
            self.recon_taps = sorted({int(t) % n_stage for t in taps})
            chans, strides = self._probe_stages(self.recon_taps)
            self.recon_decoder = ReconDecoder(chans, strides, int(self.recon_cfg.get("hidden", 256)))
            logger.info(
                "Reconstruction decoder: taps=%s channels=%s strides=%s cfg=%s (%.2fM params)",
                self.recon_taps,
                chans,
                strides,
                self.recon_cfg,
                sum(p.numel() for p in self.recon_decoder.parameters()) / 1e6,
            )

        self.to(self.device)
        # channels-last convolutions are markedly faster for EfficientNet under mixed precision;
        # weights and outputs are unchanged.
        self.model = self.model.to(memory_format=torch.channels_last)
        # Optional torch.compile of the feature extractor (~20% faster steps on an H100). The
        # compiled callable is kept OUT of the module tree so state_dict keys are unchanged.
        self._compiled_features = None
        if compile_backbone:
            try:
                # compile_mode (default None = torch's default): e.g. "reduce-overhead" replays the backbone as CUDA
                # graphs (~2.3k -> ~0.5k kernel launches per training step); speed only.
                object.__setattr__(
                    self, "_compiled_features", torch.compile(self.model.features, mode=compile_mode or None)
                )
                logger.info("Backbone feature extractor will be compiled with torch.compile")
            except Exception as exc:  # noqa: BLE001
                logger.warning("torch.compile unavailable (%s); running the backbone uncompiled", exc)
        # Reconstruction from an earlier stage: a compiled variant that also returns the tapped stages.
        self._compiled_tapped = None
        if compile_backbone and self.recon_cfg is not None and self.recon_taps != [len(self.model.features) - 1]:
            try:
                object.__setattr__(self, "_compiled_tapped", torch.compile(self._tapped_features))
            except Exception as exc:  # noqa: BLE001
                logger.warning("torch.compile of the tapped feature path failed (%s); running it uncompiled", exc)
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

    # ---------------- optional masked reconstruction ---------------- #
    @torch.no_grad()
    def _probe_stages(self, taps: List[int]) -> tuple:
        """Channels and stride of each tapped stage (one dummy pass in eval mode, no state change).

        Returns
        -------
        tuple[list[int], list[int]]
            Output channels and strides (relative to the spectrogram) of the tapped stages.
        """
        was = self.model.training
        self.model.eval()
        dev = next(self.model.parameters()).device
        x = torch.zeros(1, 3, 128, 128, device=dev)
        chans, strides = [], []
        for i, stage in enumerate(self.model.features):
            x = stage(x)
            if i in taps:
                chans.append(int(x.size(1)))
                strides.append(max(1, 128 // int(x.size(2))))
        self.model.train(was)
        return chans, strides

    def _tapped_features(self, spec: torch.Tensor) -> tuple:
        """Run the feature stack, keeping the tapped stages' outputs.

        Returns
        -------
        tuple[torch.Tensor, list[torch.Tensor]]
            Final feature map and the tapped stage outputs (finest first).
        """
        taps = []
        x = spec
        for i, stage in enumerate(self.model.features):
            x = stage(x)
            if i in self.recon_taps:
                taps.append(x)
        return x, taps

    def _recon_mask_target(self, spec: torch.Tensor, target_spec: Optional[torch.Tensor], mask_ratio: float) -> tuple:
        """Patch-mask the input and build the per-patch normalised target.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Masked input (B, 3, F, T), target (B, 1, F, T) and loss weight (B, 1, F, T): the masked
            cells, or every cell when ``mask_ratio`` is 0 (plain auto-encoding).
        """
        cfg = self.recon_cfg
        p = int(cfg.get("patch", 16))
        b, _, n_f, n_t = spec.shape
        tgt = (target_spec if target_spec is not None else spec)[:, :1].detach().float()
        gf, gt = -(-n_f // p), -(-n_t // p)
        padded = F.pad(tgt, (0, gt * p - n_t, 0, gf * p - n_f), mode="replicate")
        cells = padded.view(b, 1, gf, p, gt, p)
        mean = cells.mean(dim=(3, 5), keepdim=True)
        var = cells.var(dim=(3, 5), keepdim=True, unbiased=False)
        eps = float(cfg.get("norm_eps", 1e-2)) * tgt.var().clamp_min(1e-8)
        if bool(cfg.get("norm_pix", True)):
            cells = (cells - mean) / (var + eps).sqrt()
        target = cells.view(b, 1, gf * p, gt * p)[..., :n_f, :n_t]
        if mask_ratio <= 0:
            return spec, target, torch.ones_like(target)
        n_mask = int(round(mask_ratio * gf * gt))
        rank = torch.rand(b, gf * gt, device=spec.device).argsort(dim=1).argsort(dim=1)
        pm = (rank < n_mask).view(b, 1, gf, 1, gt, 1).expand(b, 1, gf, p, gt, p)
        pm = pm.reshape(b, 1, gf * p, gt * p)[..., :n_f, :n_t]
        floor = spec.amin(dim=(1, 2, 3), keepdim=True)
        masked = torch.where(pm, floor, spec)
        return masked, target, pm.float()

    def _features_for_recon(self, spec: torch.Tensor) -> tuple:
        """Final feature map plus the tapped stages (finest first).

        Returns
        -------
        tuple[torch.Tensor, list[torch.Tensor]]
            ``feats`` (B, C, F', T') and the decoder inputs.
        """
        last = len(self.model.features) - 1
        if self.recon_taps == [last]:
            if self._compiled_features is not None:
                feats = self._compiled_features(spec)
            else:
                feats = self.model.features(spec)
            return feats, [feats]
        fn = getattr(self, "_compiled_tapped", None) or self._tapped_features
        return fn(spec)

    def recon_forward(self, x: torch.Tensor, target_x: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Separate masked-view pass for the reconstruction loss (``recon.mode: separate``).

        Returns
        -------
        dict[str, torch.Tensor]
            ``recon_pred``, ``recon_target``, ``recon_mask`` (each (B, 1, F, T)).
        """
        spec = self.process_audio(x)
        tspec = self.process_audio(target_x) if target_x is not None else None
        ratio = float(self.recon_cfg.get("mask_ratio", 0.6))
        spec, target, weight = self._recon_mask_target(spec, tspec, ratio)
        spec = spec.contiguous(memory_format=torch.channels_last)
        # The masked view must not move the BatchNorm running statistics used at evaluation
        # (recon.keep_bn_stats, default true): momentum 0 during this pass leaves them unchanged (restoring
        # them afterwards in place would break autograd, which saves the buffers for the backward pass).
        saved = []
        if bool(self.recon_cfg.get("keep_bn_stats", True)) and self.training:
            for mod in self.model.features.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.track_running_stats:
                    saved.append((mod, mod.momentum))
                    mod.momentum = 0.0
        try:
            _, taps = self._features_for_recon(spec)
        finally:
            for mod, mom in saved:
                mod.momentum = mom
        pred = self.recon_decoder(taps, target.size(-2), target.size(-1))
        return {"recon_pred": pred, "recon_target": target, "recon_mask": weight}

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        recon_target_wav: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run the backbone and, if heads are configured, every head.

        Parameters
        ----------
        x : torch.Tensor
            Waveforms (B, T).
        padding_mask : torch.Tensor | None
            Unused (kept for API compatibility).
        recon_target_wav : torch.Tensor | None
            Optional waveforms whose log-mel is the reconstruction target (default: ``x``).

        Returns
        -------
        torch.Tensor | dict[str, torch.Tensor]
            The feature map (B, C, F, T) for a head-less model; otherwise a dict with
            ``embedding`` (B, C) and one logits tensor per head (plus ``recon_*`` tensors in
            training when the reconstruction decoder runs on this pass).
        """
        if not self.has_heads:
            return super().forward(x, padding_mask)  # (B, C, F, T)

        from avex.training.step_timing import rf

        with rf("ph:frontend"):
            spec = self.process_audio(x)
        rcfg = getattr(self, "recon_cfg", None)
        recon_on = self.training and rcfg is not None and str(rcfg.get("mode", "same")) in ("same", "none")
        if recon_on:
            # "same": the supervised input itself is patch-masked; "none": plain auto-encoding.
            ratio = 0.0 if str(rcfg.get("mode", "same")) == "none" else float(rcfg.get("mask_ratio", 0.3))
            tspec = self.process_audio(recon_target_wav) if recon_target_wav is not None else None
            spec, r_target, r_weight = self._recon_mask_target(spec, tspec, ratio)
        if self.training and self.specaug:
            spec = self._spec_augment(spec)
        spec = spec.contiguous(memory_format=torch.channels_last)
        with rf("ph:backbone"):
            if recon_on:
                feats, r_taps = self._features_for_recon(spec)
            elif self.gradient_checkpointing and self.training:
                feats = self._checkpointed_features(spec)
            elif self._compiled_features is not None:
                feats = self._compiled_features(spec)  # (B, C, F, T)
            else:
                feats = self.model.features(spec)  # (B, C, F, T)

        emb = feats.mean(dim=(2, 3))
        z = self.dropout(emb)
        out: Dict[str, torch.Tensor] = {"embedding": emb}
        if not self.training and getattr(self, "kd_embed_output", False) and hasattr(self, "kd_proj"):
            # multihead.kd.embed_output: report the projection onto the teacher's embedding space (evaluation only).
            out["embedding"] = self.kd_proj(emb)
        for name, head in self.heads.items():
            if name == "species" and getattr(self, "species_pool", "mean") == "lme":
                # Multiple-instance species head (multihead.species_pool: lme): the linear head scores every
                # spatial position of the final feature map; the clip logit is the log-mean-exp over positions.
                tok = self.dropout(feats.flatten(2).transpose(1, 2))  # (B, F'*T', C)
                lg = head(tok).float()
                out[name] = torch.logsumexp(lg, dim=1) - math.log(lg.size(1))
                if getattr(self, "emit_species_frames", False):
                    # Per-time-frame logits (log-mean-exp over frequency), for frame-level distillation only.
                    nf = feats.size(2)
                    fr = lg.view(lg.size(0), nf, feats.size(3), lg.size(-1))
                    out["species_frames"] = torch.logsumexp(fr, dim=1) - math.log(nf)  # (B, T', C)
            else:
                out[name] = head(z)
        if getattr(self, "species_pooled", None) is not None:
            out["species_pooled"] = self.species_pooled(z)
        if self.has_proto:
            with rf("ph:proto_head"):
                out["proto"] = self.prototype_logits(feats.detach())
        if self.num_sources > 0:
            with rf("ph:source_head"):
                out["source"] = self.source_out(self.source_proj(z))
        if recon_on:
            out["recon_pred"] = self.recon_decoder(r_taps, r_target.size(-2), r_target.size(-1))
            out["recon_target"] = r_target
            out["recon_mask"] = r_weight
        return out
