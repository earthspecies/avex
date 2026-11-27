# ruff: noqa: ANN202, ANN401, DOC201
"""avex wrapper for the NatureLM-audio BEATs -> AudioQformer cascade (32 kHz trick).

Runs the NatureLM Q-former encoder *inside* avex so its utterance-level embedding
(LLM hidden size, 4096-d) can be scored by the avex retrieval/clustering benchmark,
exactly alongside the BEATs-only encoders.

The encoder self-loads both BEATs and the AudioQformer from a NatureLM checkpoint
directory (``init_config.naturelm_ckpt_dir``), so the eval must NOT set an experiment
``checkpoint_path`` for it. Its code lives in the NatureLM project; we load
``ford_calltype_embedding_fewshot/encoders.py`` directly (it is self-contained: only
stdlib + torch + avex + a local ``qformer`` module) and shim the two legacy
dependencies (``esp_data`` -> ``alp_data``; ``esp_research`` on path but not installed).

As with the BEATs 32 kHz model, feed 32 kHz audio (audio_config.sample_rate=32000);
BEATs keeps its 16 kHz fbank config internally (the "trick").
"""

from __future__ import annotations

import importlib.metadata as _metadata
import importlib.util
import logging
import sys
from typing import Any, Dict, Optional

import torch

from avex.models.base_model import ModelBase

logger = logging.getLogger(__name__)

_DEFAULT_PROJECT_ROOT = "/home/david_earthspecies_org/esp-data-dev/esp-research/projects/NatureLM-audio-v1.5"
_DEFAULT_ESP_RESEARCH_SRC = "/home/david_earthspecies_org/esp-data-dev/esp-research/src"


def _load_build_encoder(project_root: str, esp_research_src: str):
    """Import the NatureLM ``build_encoder`` inside the avex venv, shimming legacy deps."""
    for path in (esp_research_src, project_root):
        if path not in sys.path:
            sys.path.insert(0, path)

    # esp_data was renamed to alp_data; alias so any transitive import resolves.
    try:
        import alp_data as _alp

        sys.modules.setdefault("esp_data", _alp)
        import alp_data.io as _alp_io

        sys.modules.setdefault("esp_data.io", _alp_io)
    except Exception:  # noqa: BLE001 - best-effort shim
        pass

    # esp_research is on sys.path but not pip-installed; its __init__ reads its own
    # distribution version metadata, which is absent -> tolerate it.
    _orig_version = _metadata.version
    _metadata.version = lambda name: ("0.0.0" if name == "esp-research" else _orig_version(name))

    # Load encoders.py directly to avoid the package __init__ (which imports
    # classify/data -> esp_data and pulls heavy deps we do not need).
    enc_path = f"{project_root}/ford_calltype_embedding_fewshot/encoders.py"
    spec = importlib.util.spec_from_file_location("nlm_encoders", enc_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["nlm_encoders"] = module
    spec.loader.exec_module(module)
    return module.build_encoder


class BeatsQformerModel(ModelBase):
    """BEATs -> AudioQformer cascade exposed as an avex feature extractor."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        audio_config: Optional[Dict[str, Any]] = None,
        init_config: Optional[Dict[str, Any]] = None,
        return_features_only: bool = True,  # noqa: ARG002 - API parity
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        super().__init__(device=device, audio_config=audio_config)
        cfg = init_config or {}
        ckpt_dir = cfg.get("naturelm_ckpt_dir")
        if not ckpt_dir:
            raise ValueError("beats_qformer requires init_config.naturelm_ckpt_dir (NatureLM checkpoint directory)")
        project_root = cfg.get("naturelm_project_root", _DEFAULT_PROJECT_ROOT)
        esp_research_src = cfg.get("esp_research_src", _DEFAULT_ESP_RESEARCH_SRC)
        encoder_name = cfg.get("encoder_name", "naturelm_qformer_220k_32khz")

        build_encoder = _load_build_encoder(project_root, esp_research_src)
        handle = build_encoder(encoder_name, naturelm_ckpt_dir=ckpt_dir)
        self.backbone = handle.backbone.to(self.device).eval()
        logger.info(
            "Built beats_qformer encoder '%s' from %s (nominal sr=%s)",
            encoder_name,
            ckpt_dir,
            getattr(handle, "sample_rate", "?"),
        )

    def _discover_embedding_layers(self) -> None:
        # Hook-based layer selection is not used; embeddings come from the cascade output.
        return

    def forward(self, x: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats, _ = self.backbone.extract_features(x, padding_mask=padding_mask, feature_only=True)
        return feats

    def extract_embeddings(  # type: ignore[override]
        self,
        x: torch.Tensor | dict[str, torch.Tensor],
        *,
        padding_mask: Optional[torch.Tensor] = None,
        aggregation: str = "mean",  # noqa: ARG002 - single pooled embedding regardless
        freeze_backbone: bool = True,
        **kwargs: Any,  # noqa: ARG002
    ) -> torch.Tensor:
        """Return the (B, 4096) mask-aware mean-pooled Q-former utterance embedding."""
        if isinstance(x, dict):
            wav = x["raw_wav"]
            padding_mask = x.get("padding_mask", padding_mask)
        else:
            wav = x
        wav = wav.to(self.device)
        pad = (
            padding_mask.to(self.device).bool() if padding_mask is not None else torch.zeros_like(wav, dtype=torch.bool)
        )

        ctx = torch.inference_mode() if freeze_backbone else torch.enable_grad()
        with ctx:
            feats, out_mask = self.backbone.extract_features(wav, padding_mask=pad, feature_only=True)
            feats = feats.float()
            if out_mask is None:
                pooled = feats.mean(dim=1)
            else:
                # out_mask True = padding -> exclude from the mean over output tokens.
                keep = (~out_mask.bool()).unsqueeze(-1).float()
                pooled = (feats * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)
        return pooled


# Public alias for consistency with other model modules.
Model = BeatsQformerModel
