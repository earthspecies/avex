"""LAION CLAP2 audio tower (arXiv 2611.11592, "LAION-Audio-XL") as a frozen embedding model.

The checkpoints are OpenCLIP dual encoders, e.g. ``laion/clap2-large-audioxl-s1B``. Only the audio
tower is kept: 128-bin log-mel (32 kHz, n_fft 1024, hop 320, 50 Hz-16 kHz) -> 16x16 patches ->
timm ``NaFlexVit`` (axial RoPE, 1 register token, attention pooling) -> 2-layer MLP projection into
the contrastive space. ``extract_embeddings`` returns that clip-level embedding, i.e. exactly
``open_clip_model.encode_audio(batch, normalize=True)``.

Variable length: every clip is cut back to its real (un-padded) length using the collater's
padding mask, patchified on its own with the official OpenCLIP transform, and the batch is then
padded at the *patch* level with ``patch_valid=False`` (what the model card prescribes for batches),
so the collater's zero padding never reaches the encoder.

Needs ``open_clip_torch>=4.2.1`` (which needs ``timm>=1.0.30``); neither is in uv.lock, install it
into the job's venv (see jobs/eval_suite_retrieval_clap2.sh).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from avex.models.base_model import ModelBase

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ID = "laion/clap2-large-audioxl-s1B"


class Model(ModelBase):
    """Frozen CLAP2 audio encoder returning the pooled, projected clip embedding."""

    def __init__(
        self,
        num_classes: Optional[int] = None,
        pretrained: bool = True,
        device: str = "cuda",
        audio_config: Optional[Dict[str, Any]] = None,
        return_features_only: bool = True,
        model_id: str = _DEFAULT_MODEL_ID,
        normalize: bool = True,
    ) -> None:
        super().__init__(device=device, audio_config=audio_config)
        try:
            import open_clip
        except ModuleNotFoundError as e:
            raise ImportError("CLAP2 needs open_clip_torch>=4.2.1: uv pip install 'open_clip_torch>=4.2.1'") from e
        if not pretrained:
            raise ValueError("clap2 only supports pretrained weights")

        self.model_id = model_id
        self.normalize = normalize
        self.input_sample_rate = int(getattr(audio_config, "sample_rate", 32000)) if audio_config else 32000

        clap, preprocess = open_clip.create_model_from_pretrained(f"hf-hub:{model_id}")
        # ``preprocess`` is an AudioNaFlexTransformFactory; calling it gives the per-clip patchify
        # transform ((waveform[C, T], sr) -> {patches, patch_coord, patch_valid}), uncapped length.
        self.patchify = preprocess()
        self.audio = clap.audio  # AudioTower: .encoder.vit (timm NaFlexVit) + .proj (MLP); text tower dropped
        self.embedding_dim = int(clap.embed_dim)
        del clap

        self.num_classes = None
        self.classifier = None
        if not return_features_only and num_classes is not None and num_classes > 0:
            self.num_classes = num_classes
            self.classifier = nn.Linear(self.embedding_dim, num_classes)

        self.to(device)
        self.eval()
        n_params = sum(p.numel() for p in self.audio.parameters())
        logger.info("CLAP2 audio tower %s: %.1fM params, embedding dim %d", model_id, n_params / 1e6, self.embedding_dim)

    def _discover_embedding_layers(self) -> None:
        # No hooks: extract_embeddings returns the pooled embedding directly (target_layers: []).
        self._layer_names = []

    def make_batch(self, audio: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Patchify each clip at its real length and pad the batch at the patch level.

        Parameters
        ----------
        audio : torch.Tensor
            Waveforms ``(B, T)`` or ``(B, C, T)`` at ``audio_config.sample_rate``.
        padding_mask : Optional[torch.Tensor]
            ``(B, T)`` bool, True where the collater right-padded.

        Returns
        -------
        Dict[str, torch.Tensor]
            ``patches (B, N, 256)``, ``patch_coord (B, N, 2)``, ``patch_valid (B, N)``.
        """
        if audio.dim() == 3:
            audio = audio.mean(dim=1)
        dev = next(self.audio.parameters()).device
        audio = audio.to(dev, dtype=torch.float32)
        n_total = audio.shape[-1]
        if padding_mask is not None:
            lengths = (~padding_mask.bool()).sum(dim=-1).tolist()
        else:
            lengths = [n_total] * audio.shape[0]
        items = [self.patchify((audio[i : i + 1, : int(n)], self.input_sample_rate)) for i, n in enumerate(lengths)]
        return {
            k: torch.nn.utils.rnn.pad_sequence([it[k] for it in items], batch_first=True) for k in items[0]
        }

    def extract_features(self, audio: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Clip-level CLAP2 embedding ``(B, embedding_dim)`` (== ``encode_audio``).

        Returns
        -------
        torch.Tensor
            Embeddings, L2-normalised when ``self.normalize``.
        """
        self.audio.eval()
        feats = self.audio(self.make_batch(audio, padding_mask))
        return F.normalize(feats, dim=-1) if self.normalize else feats

    def forward(self, audio: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Embedding, or logits when a classifier head was requested.

        Returns
        -------
        torch.Tensor
            ``(B, embedding_dim)`` or ``(B, num_classes)``.
        """
        feats = self.extract_features(audio, padding_mask)
        return self.classifier(feats) if self.classifier is not None else feats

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
            ``(B, D)``, or ``[(B, 1, D)]`` for ``aggregation="none"``.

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
