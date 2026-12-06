"""Perch-2.0-style multi-head model on the LAION CLAP2 audio encoder (``multihead.backbone: clap2``).

Same heads, outputs and training interface as :mod:`avex.models.efficientnet_multihead` (species / AudioSet /
call-type / life-stage linear heads on the clip embedding, stop-gradient prototype head on the spatial map,
low-rank source head, optional contrastive projection), with the EfficientNet replaced by the audio tower of an
OpenCLIP CLAP2 checkpoint (``laion/clap2-{xxs,xs,small,medium,large}-audioxl-s1B``, arXiv 2611.11592): a timm
``NaFlexVit`` (pre-norm EVA blocks, SwiGLU, RMSNorm, axial RoPE, one register token, attention pooling) over
16x16 patches of a 128-bin log-mel (32 kHz, n_fft 1024, hop 320, 50 Hz - 16 kHz). The contrastive projection
MLP and the text tower are dropped. The avex ``audio_config`` front-end is NOT used; only its sample rate is
checked (32 kHz).

* Front end: the official per-clip OpenCLIP patchify (``AudioNaFlexPatchify``: dB power mel, per-clip-minimum
  fill of the last partial time patch, freq-outer / time-inner token order), done batched on the GPU. Every
  clip of a batch has the same length, so all tokens are valid and attention runs unmasked (flash kernel).
* Input length: native. CLAP2 was trained on variable-length clips up to 30 s, so a 5 s crop is 8 x 32 = 256
  tokens and a 10 s crop 8 x 63 = 504 tokens in one sequence (no chunking).
* Spatial map: the final-norm patch tokens, (B, D, 8, n_time_patches); it feeds the prototype head and the
  token-level (``species_pool: lme``) species head.
* Embedding (``pool``): ``map`` = the pretrained attention pooling (default; it is what CLAP2's contrastive
  embedding is computed from), ``mean`` = mean of the patch tokens.
* Optimiser: every encoder parameter carries ``lr_scale`` = ``backbone_lr_scale * layer_decay ** (depth + 1 -
  layer)`` (layer 0 = patch embedding + register token, 1..depth = blocks, depth + 1 = final norm and attention
  pool). The heads keep the base LR. ``avex.training.optimisers.get_optimizer`` honours ``lr_scale``.
* ``drop_path``: stochastic depth, linearly increasing over the blocks (timm rule), 0 at the first block.
* ``grad_ckpt``: checkpoint every block (disables ``compile_backbone`` for the trunk, as for XenoMAE).

Needs ``open_clip_torch>=4.2.1`` (and timm>=1.0.30) in the job's venv: neither is in uv.lock (jobs/clap2_env.sh,
or ``EXTRA_PIP`` in jobs/perch2/fastmode_run.sh).

Config (``model_spec.extra_config.multihead``)::

    backbone: clap2
    clap2:
      model_id: laion/clap2-large-audioxl-s1B   (default)
      layer_decay: 0.85
      backbone_lr_scale: 1.0
      drop_path: 0.1
      pool: map                (map | mean)
      species_pool: lme        (mean = linear species head on the embedding)
      proto_pool: max          (lme = log-mean-exp over space per prototype)
      grad_ckpt: false
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from avex.models import efficientnet_multihead as emh

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "laion/clap2-large-audioxl-s1B"


def load_clap2_audio(model_id: str) -> tuple:
    """Load an OpenCLIP CLAP2 checkpoint and return ``(audio tower, patchify transform, contrastive dim)``.

    Returns
    -------
    tuple
        ``(open_clip AudioTower, AudioNaFlexPatchify, int)``; the text tower is dropped.

    Raises
    ------
    ImportError
        When open_clip_torch is not installed in this environment.
    """
    try:
        import open_clip
    except ModuleNotFoundError as e:
        raise ImportError(
            "multihead.backbone: clap2 needs open_clip_torch>=4.2.1 in the job venv (EXTRA_PIP='open_clip_torch>=4.2.1')"
        ) from e
    clap, preprocess = open_clip.create_model_from_pretrained(f"hf-hub:{model_id}")
    audio, embed_dim = clap.audio, int(clap.embed_dim)
    del clap
    return audio, preprocess(), embed_dim


class Model(nn.Module):
    """CLAP2 audio encoder + Perch-2.0-style heads (see module docstring)."""

    # Head-side methods are shared with the EfficientNet multi-head model (they only use the head attributes).
    orthogonality_loss = emh.Model.orthogonality_loss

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
        contrast_dim: int = 0,
        clap2: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        cc = dict(clap2 or {})
        sr = int(getattr(audio_config, "sample_rate", 32000) or 32000)
        if sr != 32000:
            raise ValueError(f"CLAP2 backbone needs 32 kHz audio, got sample_rate={sr}")
        if not pretrained:
            logger.warning("clap2 backbone: pretrained=false is ignored (weights come from the checkpoint and are "
                           "overwritten by any loaded state dict)")
        self.sample_rate = 32000
        self.device = torch.device(device)
        self.model_id = str(cc.get("model_id", DEFAULT_MODEL_ID))

        audio, patchify, _ = load_clap2_audio(self.model_id)
        self.vit = audio.encoder.vit  # timm NaFlexVit; the contrastive projection MLP is dropped
        del audio
        ncfg = patchify.cfg  # AudioNaFlexCfg: mel + patch geometry of the official transform
        self.mel_kw = dict(
            sample_rate=int(ncfg.sample_rate), n_fft=int(ncfg.window_size), hop_length=int(ncfg.hop_size),
            n_mels=int(ncfg.n_mels), f_min=float(ncfg.fmin), f_max=float(ncfg.fmax),
        )
        self.patch_freq, self.patch_time = int(ncfg.patch_freq), int(ncfg.patch_time)
        self.freq_tokens = int(ncfg.n_mels) // self.patch_freq
        if int(ncfg.sample_rate) != 32000 or int(ncfg.in_chans) != 1 or str(ncfg.patch_pad_mode) != "floor":
            raise ValueError(f"Unsupported CLAP2 front end {ncfg}")
        if self.vit.rope is None or self.vit.rope_is_mixed:
            raise ValueError("clap2_multihead expects the axial-RoPE NaFlexVit of the CLAP2 checkpoints")
        self.n_prefix = int(self.vit.num_prefix_tokens)
        self.depth = len(self.vit.blocks)
        self.feat_dim = int(self.vit.embed_dim)

        self.pool = str(cc.get("pool", "map"))
        if self.pool not in ("map", "mean"):
            raise ValueError(f"clap2.pool must be map or mean, got {self.pool}")
        if self.pool != "map":
            self.vit.attn_pool = None  # unused parameters would only carry stale optimiser state
        self.species_pool = str(cc.get("species_pool", "mean"))
        self.proto_pool = str(cc.get("proto_pool", "max"))

        dp = float(cc.get("drop_path", 0.0))
        if dp > 0:
            from timm.layers import DropPath

            for i, blk in enumerate(self.vit.blocks):
                rate = dp * i / max(1, self.depth - 1)
                if rate > 0:
                    blk.drop_path1, blk.drop_path2 = DropPath(rate), DropPath(rate)
        self.gradient_checkpointing = bool(cc.get("grad_ckpt", False))

        # ---- heads: identical to efficientnet_multihead.Model ----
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
        decay = float(cc.get("layer_decay", 0.75))
        top = float(cc.get("backbone_lr_scale", 1.0))
        scales = {}
        for n, p in self.vit.named_parameters():
            scales[n] = top * decay ** (self.depth + 1 - self._layer_id(n))
            p.lr_scale = scales[n]
        n_enc = sum(p.numel() for p in self.vit.parameters())
        logger.info(
            "CLAP2 multi-head (%s, encoder %.1fM params, dim %d, depth %d): heads=%s prototypes/class=%d sources=%d | "
            "encoder LR scale %.3g (patch embed) .. %.3g (top), drop_path=%s pool=%s species_pool=%s grad_ckpt=%s",
            self.model_id, n_enc / 1e6, self.feat_dim, self.depth, self.head_sizes,
            self.num_prototypes if self.has_proto else 0, self.num_sources, min(scales.values()), max(scales.values()),
            dp, self.pool, self.species_pool, self.gradient_checkpointing,
        )
        self.to(self.device)
        self._compiled_features = None
        if compile_backbone and not self.gradient_checkpointing:
            try:
                # Static shapes: a run has two batch shapes (256 x 5 s, 128 x 10 s); automatic dynamic shapes hit
                # an inductor AssertionError on the second shape (torch 2.11).
                object.__setattr__(self, "_compiled_features", torch.compile(self._blocks, dynamic=False))
            except Exception as exc:  # noqa: BLE001
                logger.warning("torch.compile unavailable (%s); running the encoder uncompiled", exc)

    def _layer_id(self, name: str) -> int:
        if name.startswith("embeds."):
            return 0
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        return self.depth + 1  # norm, attn_pool, fc_norm, head

    def enable_gradient_checkpointing(self) -> None:
        """Checkpoint every transformer block in training."""
        self.gradient_checkpointing = True

    # ------------------------------------------------------------------ #
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Waveforms (B, T) -> flattened mel patches (B, F * Tt, 256), batched copy of the OpenCLIP transform.

        Returns
        -------
        torch.Tensor
            Patches in freq-outer / time-inner order (``mel_to_patches`` with ``pad_mode="floor"``).
        """
        from open_clip.audio.dsp import log_mel_spectrogram

        if x.shape[-1] < self.mel_kw["n_fft"]:
            x = F.pad(x, (0, self.mel_kw["n_fft"] - x.shape[-1]))
        with torch.autocast(device_type=x.device.type, enabled=False):
            mel = log_mel_spectrogram(x.float(), **self.mel_kw).transpose(1, 2)  # (B, T, n_mels)
            b, t, m = mel.shape
            pt, pf, nf = self.patch_time, self.patch_freq, self.freq_tokens
            tt = max(1, -(-t // pt))
            if tt * pt > t:  # complete the last time patch with each clip's own minimum (official "floor" fill)
                fill = mel.amin(dim=(1, 2), keepdim=True).expand(b, tt * pt - t, m)
                mel = torch.cat([mel, fill], dim=1)
            patches = mel.reshape(b, tt, pt, nf, pf).permute(0, 3, 1, 4, 2).reshape(b, nf * tt, pf * pt)
        return patches

    def _blocks(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        """Embedded tokens -> final-norm tokens; unmasked attention (every token is real). Compiled if asked.

        Returns
        -------
        torch.Tensor
            Token sequence (B, n_prefix + N, D) after the final norm.
        """
        vit = self.vit
        x = vit.norm_pre(x)
        ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for blk in vit.blocks:
            x = checkpoint(blk, x, rope=rope, attn_mask=None, use_reentrant=False) if ckpt else blk(x, rope=rope)
        return vit.norm(x)

    def _trunk(self, patches: torch.Tensor) -> torch.Tensor:
        """Patches (B, N, 256) -> final-norm tokens (B, n_prefix + N, D).

        Returns
        -------
        torch.Tensor
            Token sequence after the final norm.
        """
        vit = self.vit
        b, n, _ = patches.shape
        tt = n // self.freq_tokens
        coord_cpu = torch.stack(
            [torch.arange(self.freq_tokens).repeat_interleave(tt), torch.arange(tt).repeat(self.freq_tokens)], dim=1
        )[None]  # (1, N, 2) as (freq, time), freq outer
        coord = coord_cpu.to(patches.device, non_blocking=True).expand(b, -1, -1)
        x, _ = vit.embeds(patches, patch_coord=coord, patch_valid=None)
        # Axial RoPE built for one clip (what NaFlexVit builds per grid size; CPU coords -> no GPU sync), shared.
        rope = vit._generate_rope_naflex(x[:1], coord_cpu).expand(b, -1, -1, -1)
        compiled = getattr(self, "_compiled_features", None)
        fn = compiled if (compiled is not None and not self.gradient_checkpointing) else self._blocks
        return fn(x, rope)

    def encode(self, x: torch.Tensor) -> tuple:
        """Waveforms (B, T) -> spatial map (B, D, F, Tt) and embedding (B, D).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Feature map and pooled embedding.
        """
        from avex.training.step_timing import rf

        if x.dim() == 3:
            x = x.mean(1)
        with rf("ph:frontend"):
            patches = self.patchify(x)
        b, n, _ = patches.shape
        tt = n // self.freq_tokens
        with rf("ph:backbone"):
            tokens = self._trunk(patches)
        pt = tokens[:, self.n_prefix :]
        if self.pool == "map":
            emb = self.vit.forward_head(tokens, pre_logits=True)  # attention pooling (patch tokens only)
        else:
            emb = pt.mean(1)
        feats = pt.reshape(b, self.freq_tokens, tt, self.feat_dim).permute(0, 3, 1, 2)
        return feats, emb

    def prototype_logits(self, feats: torch.Tensor) -> torch.Tensor:
        """Prototype head: ``proto_pool: max`` = efficientnet_multihead's, ``lme`` = log-mean-exp over space.

        Returns
        -------
        torch.Tensor
            Logits (B, n_species).
        """
        if self.proto_pool != "lme":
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
            if name == "species" and self.species_pool == "lme":
                # Multiple-instance species head: the linear head scores every patch token and the clip logit is
                # the log-mean-exp over tokens. Same parameters as the embedding-level head.
                tok = self.dropout(feats.flatten(2).transpose(1, 2))  # (B, N, D)
                lg = head(tok).float()
                out[name] = torch.logsumexp(lg, dim=1) - math.log(lg.size(1))
            else:
                out[name] = head(z)
        if self.has_proto:
            with rf("ph:proto_head"):
                out["proto"] = self.prototype_logits(feats.detach())
        if self.num_sources > 0:
            with rf("ph:source_head"):
                out["source"] = self.source_out(self.source_proj(z))
        return out
