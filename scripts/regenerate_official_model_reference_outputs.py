"""Regenerate the reference outputs of official ESP HF models.

This utility builds the same deterministic labeled mini-batch used by
`tests/integration/test_official_models_output_regression.py`, runs the official
HF-backed models in feature mode on CPU, and stores their pooled outputs in
`tests/integration/fixtures/official_model_outputs/reference_outputs.npz`.

The values are compared with a tolerance, so they do not depend on the machine
or the PyTorch version used to generate them. Regenerate only when weights or
preprocessing change on purpose, and check the reported differences first.

Usage:
    # All official HF models:
    uv run python scripts/regenerate_official_model_reference_outputs.py

    # Only some models (the others keep their stored values):
    uv run python scripts/regenerate_official_model_reference_outputs.py --models esp_aves2_eat_bio

    # Report differences without writing the fixture:
    uv run python scripts/regenerate_official_model_reference_outputs.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from avex import load_model  # noqa: E402
from tests.integration.official_model_outputs import (  # noqa: E402
    REFERENCE_OUTPUTS_PATH,
    build_labeled_audio_batch,
    load_reference_outputs,
    official_hf_model_names,
    pooled_output,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Regenerate official model reference outputs.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL",
        help="Optional official model names to regenerate. When omitted, all HF-backed ESP models are evaluated.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute outputs and report the difference to the stored values, without writing the fixture.",
    )
    return parser.parse_args()


def main() -> int:
    """Compute reference outputs, report changes, and write the fixture.

    Returns:
        ``0`` if every requested model produced an output, ``1`` otherwise.

    Raises:
        ValueError: If an unknown model name is requested.
    """
    args = parse_args()
    official = official_hf_model_names()
    model_names = official
    if args.models is not None:
        unknown = sorted(set(args.models).difference(official))
        if unknown:
            raise ValueError(f"Unknown or non-HF official models: {unknown}")
        model_names = [name for name in official if name in set(args.models)]

    previous = load_reference_outputs() if REFERENCE_OUTPUTS_PATH.exists() else {}
    audio, _ = build_labeled_audio_batch()

    outputs: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    for model_name in model_names:
        try:
            model = load_model(model_name, device="cpu", return_features_only=True)
            outputs[model_name] = pooled_output(model, audio, model_name)
        except Exception as exc:  # pragma: no cover - depends on environment/network
            errors[model_name] = str(exc)
            continue
        if model_name not in previous:
            change = "new"
        elif previous[model_name].shape != outputs[model_name].shape:
            change = f"shape {previous[model_name].shape} -> {outputs[model_name].shape}"
        else:
            change = f"max abs diff to stored: {np.abs(previous[model_name] - outputs[model_name]).max():.3e}"
        print(f"{model_name}: shape={outputs[model_name].shape} {change}")

    if errors:
        print("\nErrors (models skipped):")
        for name in sorted(errors):
            print(f"- {name}: {errors[name]}")

    if args.dry_run:
        print("\nDry run: fixture not written.")
        return 1 if errors else 0

    # Keep stored values of official models that were not regenerated; drop removed models.
    merged = {name: previous[name] for name in official if name in previous}
    merged.update(outputs)
    REFERENCE_OUTPUTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(REFERENCE_OUTPUTS_PATH, **{name: merged[name] for name in sorted(merged)})
    print(f"\nWrote {len(merged)} models to {REFERENCE_OUTPUTS_PATH}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
