"""Shared helpers for the official model output regression test and its fixture.

The reference outputs are stored as float32 arrays and compared with a
tolerance, not hashed. Outputs of the same weights differ by about 1e-6 across
PyTorch versions, thread counts and CPUs, while different weights differ by
about 1 to 10, so a tolerance of 1e-3 separates the two cases on any machine.

Used by ``tests/integration/test_official_models_output_regression.py`` and
``scripts/regenerate_official_model_reference_outputs.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import torch

from avex.models.utils.registry import get_checkpoint_path, list_models

REFERENCE_OUTPUTS_PATH: Final[Path] = (
    Path(__file__).resolve().parent / "fixtures" / "official_model_outputs" / "reference_outputs.npz"
)

# Measured spread for identical weights (torch 2.5.1 / 2.6.0 / 2.11.0, 1 or 2 threads): <= 5e-6.
# Measured difference between two official models of the same architecture: >= 2.5.
OUTPUT_ATOL: Final[float] = 1e-3
OUTPUT_RTOL: Final[float] = 1e-3

_HF_PREFIX: Final[str] = "hf://"


def official_hf_model_names() -> list[str]:
    """Return official ESP model names with HF-backed checkpoints.

    Returns:
        Sorted list of registry model names whose checkpoint paths start with
        the Hugging Face URI prefix.
    """
    names: list[str] = []
    for model_name in list_models().keys():
        if not model_name.startswith("esp_"):
            continue
        checkpoint_path = get_checkpoint_path(model_name)
        if checkpoint_path is not None and checkpoint_path.startswith(_HF_PREFIX):
            names.append(model_name)
    return sorted(names)


def build_labeled_audio_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic labeled mini-batch with three synthetic classes.

    Returns:
        Tuple of `(audio, labels)` where audio has shape `(6, 16000)` and labels
        has shape `(6,)`.
    """
    sample_rate = 16_000
    # Discrete-time grid: 16000 samples at 16kHz for 1 second (endpoint excluded).
    t = torch.arange(sample_rate, dtype=torch.float32) / float(sample_rate)
    freqs = (220.0, 440.0, 880.0)

    clips: list[torch.Tensor] = []
    labels: list[int] = []
    for class_index, freq in enumerate(freqs):
        base = torch.sin(2.0 * torch.pi * freq * t)
        for amplitude in (0.8, 0.9):
            clips.append((amplitude * base).to(torch.float32))
            labels.append(class_index)

    return torch.stack(clips, dim=0), torch.tensor(labels, dtype=torch.long)


def pooled_output(model: torch.nn.Module, audio: torch.Tensor, model_name: str) -> np.ndarray:
    """Run a model on CPU and pool its output to clip level.

    Args:
        model: Model in feature-extraction mode.
        audio: Input batch shaped `(B, T)`.
        model_name: Name used in error messages.

    Returns:
        Float32 array shaped `(B, D)` after temporal/spatial mean pooling when needed.

    Raises:
        ValueError: If model output tensor rank is not 2, 3, or 4.
    """
    model.eval()
    with torch.no_grad():
        output = model(audio)

    if output.dim() == 2:
        pooled = output
    elif output.dim() == 3:
        pooled = output.mean(dim=1)
    elif output.dim() == 4:
        pooled = output.mean(dim=(2, 3))
    else:
        raise ValueError(f"Unsupported output rank for {model_name}: shape={tuple(output.shape)}")
    return pooled.detach().cpu().to(torch.float32).numpy()


def load_reference_outputs() -> dict[str, np.ndarray]:
    """Load the stored reference outputs.

    Returns:
        Mapping of model name to float32 array shaped `(B, D)`.
    """
    with np.load(REFERENCE_OUTPUTS_PATH) as data:
        return {name: data[name] for name in data.files}
