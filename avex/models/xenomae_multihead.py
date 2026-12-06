"""Perch-2.0-style multi-head model on the XenoMAE ViT-B/16 encoder (``multihead.backbone: xenomae``).

Same heads, outputs and training interface as :mod:`avex.models.efficientnet_multihead` (species / AudioSet /
call-type / life-stage linear heads on the mean embedding, stop-gradient prototype head on the spatial map,
low-rank source head, optional contrastive projection), with the EfficientNet replaced by the XenoMAE encoder
and its own front-end (:mod:`avex.models.xenomae_vit`). The avex ``audio_config`` front-end is NOT used; only
its sample rate is checked (32 kHz).

* Input length: the encoder has a fixed 5 s (8 x 32 patch) grid. A longer waveform (10 s training crops) is cut
  into 5 s chunks (zero-padded to a multiple of 5 s), each chunk is encoded on its own (peak-normalised on its
  own, as XenoMAE was trained), and the chunks' patch tokens are laid side by side in time: the spatial map is
  (B, 768, 8, 32 * n_chunks) and the embedding is the mean over all patch tokens.
* Embedding (``pool``): ``mean`` = mean of the final-norm patch tokens (default), ``cls`` = the CLS token
  (mean over chunks).
* Optimiser: every encoder parameter carries ``lr_scale`` = ``backbone_lr_scale * layer_decay ** (13 - layer)``
  (layer-wise LR decay as in MAE fine-tuning; layer 0 = patch embedding, 13 = final norm). The heads keep the
  base LR. ``avex.training.optimisers.get_optimizer`` honours ``lr_scale``.

Config (``model_spec.extra_config.multihead``)::

    backbone: xenomae
    xenomae:
      checkpoint: ~/esp-data-dev/perch2/xenomae/artifacts/base/model.safetensors   (default; gs:// also works)
      layer_decay: 0.75
      backbone_lr_scale: 0.25
      drop_path: 0.1
      pool: mean
      species_pool: mean        (lme = species head on every patch token, log-mean-exp over tokens)
      grad_ckpt: false
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from avex.models import efficientnet_multihead as emh
from avex.models.xenomae_vit import CLIP_SAMPLES, GRID, XenoMAEEncoder, XenoMAEFrontend, layer_decay_scales
from avex.models import xenomae_vit as xv

logger = logging.getLogger(__name__)

DEFAULT_CKPT = "~/esp-data-dev/perch2/xenomae/artifacts/base/model.safetensors"
MAE_CKPT = "~/esp-data-dev/perch2/xenomae/moritz_earthspecies_org/soundscape_mae/checkpoints/XC_1M.ckpt"
MAE_CKPT_GCS = "gs://foundation-models/perch2-recreation/xenomae/checkpoints/XC_1M.ckpt"
CLS_CKPT = "~/esp-data-dev/perch2/xenomae/artifacts/xc-classifier/model.safetensors"
GCS_CKPT ="gs://foundation-models/perch2-recreation/xenomae/artifacts/base/model.safetensors"


def _local_copy(path: str) -> str:
    import subprocess
    import tempfile

    local = os.path.join(tempfile.gettempdir(), f"xenomae_{os.getpid()}_{os.path.basename(path)}")
    subprocess.run(["gsutil", "-q", "cp", path, local], check=True)
    return local


def _load_encoder_state(path: str) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    path = os.path.expanduser(path)
    if path.startswith("gs://"):
        import subprocess
        import tempfile

        local = os.path.join(tempfile.gettempdir(), f"xenomae_base_{os.getpid()}.safetensors")
        subprocess.run(["gsutil", "-q", "cp", path, local], check=True)
        path = local
    state = load_file(path)
    return {k.removeprefix("encoder."): v for k, v in state.items()}


class Model(nn.Module):
    """XenoMAE encoder + Perch-2.0-style heads (see module docstring)."""

    # Head-side methods are shared with the EfficientNet multi-head model (they only use the head attributes).
    orthogonality_loss = emh.Model.orthogonality_loss
    _spec_augment = emh.Model._spec_augment

    def __init__(
        self,
        device: str = "cuda",
        audio_config: Any = None,
        pretrained: bool = True,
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
        xenomae: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        xc = dict(xenomae or {})
        sr = int(getattr(audio_config, "sample_rate", 32000) or 32000)
        if sr != 32000:
            raise ValueError(f"XenoMAE backbone needs 32 kHz audio, got sample_rate={sr}")
        self.sample_rate = 32000
        self.device = torch.device(device)
        self.frontend = XenoMAEFrontend()
        self.encoder = XenoMAEEncoder(drop_path=float(xc.get("drop_path", 0.0)))
        self.pool = str(xc.get("pool", "mean"))
        self.species_pool = str(xc.get("species_pool", "mean"))  # "lme": per-token species logits, log-mean-exp
        self.proto_pool = str(xc.get("proto_pool", "max"))  # "lme": log-mean-exp over space per prototype
        self.joint_chunks = bool(xc.get("joint_10s", False))  # 10 s crops as one 513-token sequence
        self.fusion = str(xc.get("fusion", "last"))  # "layerwise": heads read a softmax-weighted sum of all blocks
        self.feat_dim = 768
        if self.fusion == "layerwise":
            depth = self.encoder.depth
            self.fusion_weights = nn.Parameter(torch.zeros(depth))
            self.fusion_norms = nn.ModuleList([nn.LayerNorm(self.feat_dim, eps=1e-6) for _ in range(depth)])
        if pretrained:
            # Default: the exported base encoder; else the xc-classifier artifact, whose encoder is the same
            # frozen XC_1M encoder (its head keys are ignored); else the GCS copy of the base artifact.
            src = xc.get("checkpoint") or next(
                (p for p in (DEFAULT_CKPT, CLS_CKPT) if os.path.exists(os.path.expanduser(p))), GCS_CKPT
            )
            res = self.encoder.load_state_dict(_load_encoder_state(src), strict=False)
            unexpected = [k for k in res.unexpected_keys if not k.startswith(("head.", "layer_weights", "layer_norms."))]
            # pos_embed is a fixed sincos table (identical to the one built here) if an export omits the buffer.
            missing = [k for k in res.missing_keys if k != "pos_embed"]
            if missing or unexpected:
                raise RuntimeError(f"XenoMAE checkpoint {src}: missing {missing} unexpected {unexpected}")
            logger.info("XenoMAE encoder loaded from %s", src)
        self.gradient_checkpointing = False
        if xc.get("grad_ckpt"):
            self.enable_gradient_checkpointing()

        # ---- heads: identical to efficientnet_multihead.Model ----
        self.specaug = dict(specaug) if specaug else None
        self.head_sizes = {k: int(v) for k, v in (head_sizes or {}).items() if v and int(v) > 0}
        unknown = set(self.head_sizes) - set(emh.LINEAR_HEADS)
        if unknown:
            raise ValueError(f"Unknown heads {sorted(unknown)}; expected a subset of {emh.LINEAR_HEADS}")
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
        if species_bias_init is not None and n_species > 0:
            nn.init.constant_(self.heads["species"].bias, float(species_bias_init))
            if self.has_proto:
                nn.init.constant_(self.proto_bias, float(species_bias_init))
        if self.num_sources > 0:
            self.source_proj = nn.Linear(self.feat_dim, source_rank, bias=False)
            self.source_out = nn.Linear(source_rank, self.num_sources)
        if contrast_dim and contrast_dim > 0:
            self.contrast_proj = nn.Sequential(
                nn.Linear(self.feat_dim, 1024), nn.ReLU(inplace=True), nn.Linear(1024, int(contrast_dim))
            )

        # ---- layer-wise LR decay: read by get_optimizer through the `lr_scale` attribute ----
        decay = float(xc.get("layer_decay", 0.75))
        top = float(xc.get("backbone_lr_scale", 0.25))
        scales = layer_decay_scales(self.encoder, decay, top)
        for n, p in self.encoder.named_parameters():
            p.lr_scale = scales[n]
        logger.info(
            "XenoMAE multi-head: heads=%s prototypes/class=%d sources=%d | encoder LR scale %.3g (patch embed) .. "
            "%.3g (final norm), drop_path=%s pool=%s grad_ckpt=%s",
            self.head_sizes, self.num_prototypes if self.has_proto else 0, self.num_sources,
            min(scales.values()), max(scales.values()), xc.get("drop_path", 0.0), self.pool, self.gradient_checkpointing,
        )
        # ---- optional MAE reconstruction auxiliary loss (multihead.xenomae.mae_aux; off unless given) ----
        # {weight, mask_ratio (0.75 as pretrained), decoder_lr_scale (0.25), checkpoint (the MAE pretraining
        # checkpoint holding decoder.*)}. In training, the same 5 s chunk spectrograms the supervised pass sees
        # (after mixing; before SpecAugment) go through a second, masked encoder pass and the pretrained decoder;
        # forward returns ``mae_loss`` = weight * loss (added by the strategy) and ``mae_loss_raw``.
        self.mae_aux = dict(xc.get("mae_aux") or {}) or None
        if self.mae_aux is not None and float(self.mae_aux.get("weight", 0)) > 0:
            self.mae_decoder = xv.XenoMAEDecoder()
            if pretrained:
                src = os.path.expanduser(self.mae_aux.get("checkpoint") or MAE_CKPT)
                if src.startswith("gs://") or not os.path.exists(src):
                    src = _local_copy(MAE_CKPT_GCS if not src.startswith("gs://") else src)
                state = torch.load(src, map_location="cpu", mmap=True, weights_only=True)
                state = state.get("model", state)
                dec = {k.removeprefix("decoder."): v for k, v in state.items() if k.startswith("decoder.")}
                self.mae_decoder.load_state_dict(dec, strict=True)
                logger.info("MAE aux decoder loaded from %s (%d tensors); cfg %s", src, len(dec), self.mae_aux)
            for p_ in self.mae_decoder.parameters():
                p_.lr_scale = float(self.mae_aux.get("decoder_lr_scale", 0.25))
        else:
            self.mae_aux = None
        self.to(self.device)
        self._compiled_features = None
        if compile_backbone:
            try:
                object.__setattr__(self, "_compiled_features", torch.compile(self.encoder))
            except Exception as exc:  # noqa: BLE001
                logger.warning("torch.compile unavailable (%s); running the encoder uncompiled", exc)

    def enable_gradient_checkpointing(self) -> None:
        """Checkpoint every transformer block in training."""
        self.gradient_checkpointing = True
        self.encoder.grad_ckpt = True

    # ------------------------------------------------------------------ #
    def encode(self, x: torch.Tensor) -> tuple:
        """Waveforms (B, T) -> spatial map (B, 768, 8, 32 * n_chunks) and embedding (B, 768).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Feature map and pooled embedding.
        """
        if x.dim() == 3:
            x = x.mean(1)
        b, t = x.shape
        k = max(1, -(-t // CLIP_SAMPLES))
        if t < k * CLIP_SAMPLES:
            x = F.pad(x, (0, k * CLIP_SAMPLES - t))
        from avex.training.step_timing import rf

        chunks = x.reshape(b * k, CLIP_SAMPLES)
        with rf("ph:frontend"), torch.autocast(device_type=chunks.device.type, enabled=False):
            spec = self.frontend(chunks)
        if self.training and getattr(self, "mae_aux", None) is not None:
            self.__dict__["_mae_spec"] = spec  # for the auxiliary masked pass in forward (not a module attribute)
        if self.training and self.specaug:
            spec = self._spec_augment(spec)
        enc = self._compiled_features if (self._compiled_features is not None and not self.gradient_checkpointing) else self.encoder
        joint = k if (k > 1 and getattr(self, "joint_chunks", False)) else 1
        fusion = getattr(self, "fusion", "last") == "layerwise"
        with rf("ph:backbone"):
            if joint == 1 and not fusion:
                tokens, hidden = enc(spec)  # (b*k, 257, 768)
            else:  # joint: (b, 1 + k*256, 768)
                tokens, hidden = enc(spec, return_hidden=fusion, joint_chunks=joint)
        gh, gw = GRID
        patches = tokens[:, 1:].reshape(b, k, gh, gw, self.feat_dim)
        if self.pool == "cls":
            emb = tokens[:, 0].reshape(b, -1, self.feat_dim).mean(1)
        else:
            emb = patches.mean(dim=(1, 2, 3))
        if fusion:
            # Heads (species, prototype) read a learned softmax-weighted sum of every block's output, each block
            # normalised on its own (as in XenoMAE's layerwise probe); the embedding stays the last layer's.
            w = torch.softmax(self.fusion_weights.float(), dim=0).to(hidden[0].dtype)
            fused = None
            for i, (norm, h) in enumerate(zip(self.fusion_norms, hidden, strict=True)):
                fused = w[i] * norm(h) if fused is None else fused + w[i] * norm(h)
            patches = fused[:, 1:].reshape(b, k, gh, gw, self.feat_dim)
        feats = patches.permute(0, 4, 2, 1, 3).reshape(b, self.feat_dim, gh, k * gw)
        return feats, emb

    def prototype_logits(self, feats: torch.Tensor) -> torch.Tensor:
        """Prototype head. ``proto_pool: max`` (default) is efficientnet_multihead's; ``lme`` pools each prototype's
        scaled cosine map by log-mean-exp over space instead of max (then max over the class's prototypes).

        Returns
        -------
        torch.Tensor
            Logits (B, n_species).
        """
        if getattr(self, "proto_pool", "max") != "lme":
            return emh.Model.prototype_logits(self, feats)
        z = F.normalize(feats.float(), dim=1)
        protos = F.normalize(self.prototypes.float(), dim=1)
        sim = F.conv2d(z, protos[:, :, None, None]) * self.proto_log_scale.exp()  # (B, n*P, F, T)
        sim = torch.logsumexp(sim.flatten(2), dim=2) - math.log(sim.shape[2] * sim.shape[3])
        sim = sim.view(sim.size(0), -1, self.num_prototypes).amax(dim=2)
        return sim + self.proto_bias

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,  # noqa: ARG002
        recon_target_wav: Optional[torch.Tensor] = None,  # noqa: ARG002
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Same outputs as efficientnet_multihead.Model.forward (no reconstruction decoder).

        Returns
        -------
        torch.Tensor | dict[str, torch.Tensor]
            Feature map for a head-less model, else ``embedding`` plus one logits tensor per head.
        """
        from avex.training.step_timing import rf

        feats, emb = self.encode(x)
        if not self.has_heads:
            return feats
        z = self.dropout(emb)
        out: Dict[str, torch.Tensor] = {"embedding": emb}
        for name, head in self.heads.items():
            if name == "species" and getattr(self, "species_pool", "mean") == "lme":
                # Multiple-instance species head: the linear head scores every patch token and the clip logit is
                # the log-mean-exp over tokens (between mean and max pooling), so a call that fills a few patches
                # of a soundscape is not averaged away. Same parameters as the mean-pooled head.
                tok = self.dropout(feats.flatten(2).transpose(1, 2))  # (B, N, 768)
                lg = head(tok).float()
                out[name] = torch.logsumexp(lg, dim=1) - math.log(lg.size(1))
                if getattr(self, "emit_species_frames", False):
                    # Per-time-frame logits (log-mean-exp over frequency), for frame-level distillation only.
                    nf = feats.size(2)
                    fr = lg.view(lg.size(0), nf, feats.size(3), lg.size(-1))
                    out["species_frames"] = torch.logsumexp(fr, dim=1) - math.log(nf)  # (B, T', C)
            else:
                out[name] = head(z)
        if self.has_proto:
            with rf("ph:proto_head"):
                out["proto"] = self.prototype_logits(feats.detach())
        if self.num_sources > 0:
            with rf("ph:source_head"):
                out["source"] = self.source_out(self.source_proj(z))
        spec = self.__dict__.pop("_mae_spec", None)
        if self.training and spec is not None:
            with rf("ph:mae_aux"):
                latent, mask, ids_restore = self.encoder.forward_masked(spec, float(self.mae_aux.get("mask_ratio", 0.75)))
                raw = xv.mae_loss(spec, self.mae_decoder(latent, ids_restore), mask)
            out["mae_loss_raw"] = raw
            out["mae_loss"] = float(self.mae_aux["weight"]) * raw
        return out
