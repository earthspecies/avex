"""Regression tests for official model checkpoint outputs on labeled audio.

This test complements checksum verification by asserting that official checkpoints
are actually applied and produce stable numerical outputs on a deterministic
labeled mini-batch.

Three kinds of checks:

1. Outputs match stored reference values within a tolerance
   (``fixtures/official_model_outputs/reference_outputs.npz``).
2. The loader found (almost) every model parameter in the checkpoint.
3. Official models that share an architecture produce different outputs.

Checks 2 and 3 need no reference values, so they also catch a checkpoint that
was never applied (the reference would then simply pin the wrong output).

Reference values are compared with ``np.testing.assert_allclose``, not hashed:
they hold on any machine and PyTorch version. Regenerate them only when weights
or preprocessing change on purpose:

    uv run python scripts/regenerate_official_model_reference_outputs.py
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pytest
import torch

from avex import load_model
from avex.models.utils.registry import get_model_spec
from tests.integration.official_model_outputs import (
    OUTPUT_ATOL,
    OUTPUT_RTOL,
    REFERENCE_OUTPUTS_PATH,
    build_labeled_audio_batch,
    load_reference_outputs,
    official_hf_model_names,
    pooled_output,
)

# Share of model parameters that must be present in the checkpoint. Official
# checkpoints legitimately miss a few entries (recomputed fbank buffers, the
# stripped classifier, the unused BEATs predictor), never more than 2%.
_MIN_MATCHED_FRACTION = 0.95

# Outputs of two different official models differ by more than 1; identical
# weights differ by about 1e-6. Anything below this means "same weights".
_MIN_DISTINCT_MODELS_DIFF = 1e-2

_LOADER_LOGGER = "avex.models.utils.load"
_MATCHED_RE = re.compile(r"Checkpoint loaded: (\d+)/(\d+) params matched")

_REFERENCE_OUTPUTS: dict[str, np.ndarray] = load_reference_outputs()
_OFFICIAL_MODEL_NAMES_FOR_OUTPUT_REGRESSION: tuple[str, ...] = tuple(sorted(_REFERENCE_OUTPUTS))


@dataclass(frozen=True)
class _ModelRun:
    """Result of loading one official model and running the labeled batch."""

    output: np.ndarray
    matched_params: int
    total_params: int


class _MatchedParamsHandler(logging.Handler):
    """Collect the loader's ``params matched`` report."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.counts: tuple[int, int] | None = None

    def emit(self, record: logging.LogRecord) -> None:
        match = _MATCHED_RE.search(record.getMessage())
        if match:
            self.counts = (int(match.group(1)), int(match.group(2)))


_RUN_CACHE: dict[str, _ModelRun] = {}


def _run_official_model(model_name: str) -> _ModelRun:
    """Load an official model once and run the labeled batch on CPU.

    Args:
        model_name: Official model registry key.

    Returns:
        Pooled output and the loader's parameter-match counts.
    """
    if model_name in _RUN_CACHE:
        return _RUN_CACHE[model_name]

    audio, labels = build_labeled_audio_batch()
    assert torch.equal(labels, torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)), (
        "Labeled batch must have stable, expected labels."
    )

    handler = _MatchedParamsHandler()
    loader_logger = logging.getLogger(_LOADER_LOGGER)
    previous_level = loader_logger.level
    loader_logger.addHandler(handler)
    loader_logger.setLevel(logging.INFO)
    try:
        model = load_model(model_name, device="cpu", return_features_only=True)
    except (OSError, ConnectionError, TimeoutError) as exc:  # pragma: no cover - network/model availability
        pytest.skip(f"Unable to load model {model_name!r}: {exc}")
    finally:
        loader_logger.removeHandler(handler)
        loader_logger.setLevel(previous_level)

    assert handler.counts is not None, (
        f"The loader did not report how many parameters of {model_name} matched the checkpoint "
        f"(expected a log line matching {_MATCHED_RE.pattern!r} from {_LOADER_LOGGER})."
    )

    run = _ModelRun(
        output=pooled_output(model, audio, model_name),
        matched_params=handler.counts[0],
        total_params=handler.counts[1],
    )
    _RUN_CACHE[model_name] = run
    return run


def _same_architecture_pairs() -> list[tuple[str, str]]:
    """Pair up official models that share a model type.

    Returns:
        Sorted list of `(model_a, model_b)` pairs with the same ``model_spec.name``.
    """
    from avex.models.utils import registry

    registry.initialize_registry()
    by_type: dict[str, list[str]] = {}
    for model_name in _OFFICIAL_MODEL_NAMES_FOR_OUTPUT_REGRESSION:
        spec = get_model_spec(model_name)
        if spec is not None:
            by_type.setdefault(spec.name, []).append(model_name)
    pairs: list[tuple[str, str]] = []
    for names in by_type.values():
        pairs.extend(combinations(sorted(names), 2))
    return sorted(pairs)


@pytest.mark.slow
class TestOfficialModelsOutputRegression:
    """Regression tests for official model numerical output stability."""

    @pytest.fixture(autouse=True)
    def _ensure_registry_initialized(self) -> None:
        """Ensure model registry is populated before each test."""
        from avex.models.utils import registry

        registry.initialize_registry()

    def test_reference_table_covers_all_official_hf_models(self) -> None:
        """Ensure every official HF model has stored reference outputs."""
        official = set(official_hf_model_names())
        expected = set(_REFERENCE_OUTPUTS)
        assert expected == official, (
            f"Reference outputs in {REFERENCE_OUTPUTS_PATH.name} must exactly match the official HF models. "
            "Regenerate with scripts/regenerate_official_model_reference_outputs.py.\n"
            f"Reference-only: {sorted(expected - official)}\n"
            f"Official-only: {sorted(official - expected)}"
        )

    @pytest.mark.parametrize("model_name", _OFFICIAL_MODEL_NAMES_FOR_OUTPUT_REGRESSION)
    def test_checkpoint_covers_model_parameters(self, model_name: str) -> None:
        """The checkpoint must provide (almost) all parameters of the model."""
        run = _run_official_model(model_name)
        fraction = run.matched_params / run.total_params
        assert fraction >= _MIN_MATCHED_FRACTION, (
            f"Only {run.matched_params}/{run.total_params} parameters of {model_name} were found in its "
            "checkpoint; the rest keep their initial values. The checkpoint key layout probably does not "
            "match the model."
        )

    @pytest.mark.parametrize("model_name", _OFFICIAL_MODEL_NAMES_FOR_OUTPUT_REGRESSION)
    def test_official_model_output_matches_reference(self, model_name: str) -> None:
        """Assert model output matches the stored reference values within tolerance."""
        run = _run_official_model(model_name)
        reference = _REFERENCE_OUTPUTS[model_name]

        assert run.output.shape == reference.shape, (
            f"Output shape of {model_name} changed: expected {reference.shape}, got {run.output.shape}."
        )
        np.testing.assert_allclose(
            run.output,
            reference,
            rtol=OUTPUT_RTOL,
            atol=OUTPUT_ATOL,
            err_msg=(
                f"Output of {model_name} differs from the stored reference. A max difference around 1e-5 "
                "is numerical noise; a difference around 1 means different weights or preprocessing. "
                "If the change is intended, regenerate with "
                "scripts/regenerate_official_model_reference_outputs.py."
            ),
        )

    @pytest.mark.parametrize(("model_a", "model_b"), _same_architecture_pairs())
    def test_models_sharing_an_architecture_differ(self, model_a: str, model_b: str) -> None:
        """Two official models must not produce the same output.

        Identical outputs mean both fell back to the same initial weights,
        i.e. neither checkpoint was applied.
        """
        max_diff = float(np.abs(_run_official_model(model_a).output - _run_official_model(model_b).output).max())
        assert max_diff > _MIN_DISTINCT_MODELS_DIFF, (
            f"{model_a} and {model_b} produce the same output (max abs diff {max_diff:.2e}). "
            "Their checkpoints are probably not being applied."
        )
