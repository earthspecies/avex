"""Frozen XenoMAE ViT-B/16 backbone of a multi-head run (``multihead.backbone: xenomae``) for the avex suite.

The multi-head XenoMAE model (:mod:`avex.models.xenomae_multihead`) is a plain ``nn.Module`` built by
``get_model``; ``avex evaluate`` builds models through the ModelBase registry instead, so this thin wrapper
re-creates just the backbone (front-end + encoder, same parameter names: ``frontend.*``, ``encoder.*``) and
loads a training checkpoint's backbone weights; every head key is ignored.

Embedding = exactly what the multi-head model returns as ``embedding`` (and what
scripts/perch2/eval_fastmode.py scores): the mean of the final-norm patch tokens of each 5 s chunk
(``pool: cls`` = the CLS token instead). Longer input is cut into 5 s chunks, each peak-normalised and
encoded on its own; chunks that are entirely collater padding are left out of the mean. With
``audio_config.target_length_seconds: 5`` (the suite setting, as for Perch 2.0) every clip is one chunk.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from avex.models.base_model import ModelBase
from avex.models.xenomae_vit import CLIP_SAMPLES, XenoMAEEncoder, XenoMAEFrontend

logger = logging.getLogger(__name__)


class Model(ModelBase):
    """XenoMAE front-end + encoder returning the pooled clip embedding (768-d)."""

    def __init__(
        self,
        num_classes: Optional[int] = None,  # noqa: ARG002
        pretrained: bool = False,
        device: str = "cuda",
        audio_config: Optional[Dict[str, Any]] = None,
        return_features_only: bool = True,  # noqa: ARG002
        pool: str = "mean",
    ) -> None:
        super().__init__(device=device, audio_config=audio_config)
        sr = int(getattr(audio_config, "sample_rate", 32000) or 32000) if audio_config else 32000
        if sr != 32000:
            raise ValueError(f"XenoMAE needs 32 kHz audio, got sample_rate={sr}")
        self.frontend = XenoMAEFrontend()
        self.encoder = XenoMAEEncoder()
        self.pool = pool
        if pretrained:
            # The published base encoder (no multi-head fine-tuning); a checkpoint_path overrides it.
            from avex.models.xenomae_multihead import DEFAULT_CKPT, _load_encoder_state

            self.encoder.load_state_dict(_load_encoder_state(DEFAULT_CKPT), strict=False)
        self.to(device)
        self.eval()

    def _discover_embedding_layers(self) -> None:
        # No hooks: extract_embeddings returns the pooled embedding directly (target_layers: []).
        self._layer_names = []

    @torch.no_grad()
    def extract_features(self, audio: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Waveforms (B, T) or (B, C, T) at 32 kHz -> (B, 768).

        Returns
        -------
        torch.Tensor
            Pooled embeddings in float32.
        """
        self.eval()
        dev = self.encoder.cls_token.device
        if audio.dim() == 3:
            audio = audio.mean(1)
        audio = audio.to(dev, dtype=torch.float32)
        b, t = audio.shape
        k = max(1, -(-t // CLIP_SAMPLES))
        if t < k * CLIP_SAMPLES:
            audio = F.pad(audio, (0, k * CLIP_SAMPLES - t))
        tokens, _ = self.encoder(self.frontend(audio.reshape(b * k, CLIP_SAMPLES)))  # (b*k, 257, 768)
        per_chunk = tokens[:, 0] if self.pool == "cls" else tokens[:, 1:].mean(1)
        per_chunk = per_chunk.reshape(b, k, -1)
        if padding_mask is None or k == 1:
            return per_chunk.mean(1)
        real = ~padding_mask.to(dev).bool()
        real = F.pad(real, (0, k * CLIP_SAMPLES - real.shape[-1]))
        w = real.reshape(b, k, CLIP_SAMPLES).any(-1).float()
        w[w.sum(1) == 0, 0] = 1.0  # all-padding clip: keep the first chunk
        return (per_chunk * w[..., None]).sum(1) / w.sum(1, keepdim=True)

    def forward(self, audio: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pooled embedding.

        Returns
        -------
        torch.Tensor
            ``(B, 768)``.
        """
        return self.extract_features(audio, padding_mask)

    def extract_embeddings(
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        *,
        padding_mask: Optional[torch.Tensor] = None,
        aggregation: str = "mean",
    ) -> torch.Tensor | list[torch.Tensor]:
        """Return the pooled embedding; the model pools itself, so ``aggregation`` is a no-op.

        Returns
        -------
        torch.Tensor | list[torch.Tensor]
            ``(B, 768)``, or ``[(B, 1, 768)]`` for ``aggregation="none"``.

        Raises
        ------
        ValueError
            On an unknown aggregation.
        """
        if isinstance(x, dict):
            audio, padding_mask = x["raw_wav"], x.get("padding_mask", padding_mask)
        else:
            audio = x
        emb = self.extract_features(audio, padding_mask)
        if aggregation == "none":
            return [emb.unsqueeze(1)]
        if aggregation in ("mean", "max", "cls_token"):
            return emb
        raise ValueError(f"Unsupported aggregation method: {aggregation}")
