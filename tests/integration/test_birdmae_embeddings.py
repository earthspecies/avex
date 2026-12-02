"""Integration tests for Bird-MAE embeddings and probes (downloads the Hub weights).

Bird-MAE Base runs in the regular integration suite; Bird-MAE huge (2.4 GB) is
marked slow.
"""

from importlib import resources

import numpy as np
import pytest
import torch

from avex.configs import ProbeConfig
from avex.models.birdmae import Model as BirdMAEModel
from avex.models.probes.utils import build_probe_from_config
from avex.models.utils import registry

SAMPLE_RATE = 32_000

# Expected first 20 values of the pooled embedding of the step signal (captured with seed=42)
EXPECTED_FIRST_20 = {
    "bird_mae_base": [
        -0.06036991998553276,
        -0.13504789769649506,
        -0.13876229524612427,
        0.09158923476934433,
        -0.21436402201652527,
        -0.059929270297288895,
        0.7124104499816895,
        -0.37464407086372375,
        -0.3985104560852051,
        0.22824211418628693,
        0.07699888199567795,
        0.911077082157135,
        -0.6609679460525513,
        -0.08107857406139374,
        -0.7753087282180786,
        -1.1783827543258667,
        0.03128887340426445,
        0.5149943232536316,
        -0.3918374478816986,
        0.6882103085517883,
    ],
    "bird_mae_huge": [
        0.04772903025150299,
        -0.1426950842142105,
        -0.07609247416257858,
        -0.011589772999286652,
        0.02564980462193489,
        0.18332555890083313,
        -0.1758623868227005,
        -1.0301880836486816,
        -0.2182706892490387,
        0.21424804627895355,
        -0.5792913436889648,
        -0.23393918573856354,
        0.060210637748241425,
        0.059782978147268295,
        -0.22000353038311005,
        -0.05636899173259735,
        0.0024262170772999525,
        -0.023364800959825516,
        0.05921206623315811,
        0.05668172240257263,
    ],
}

EXPECTED_EMBEDDING_DIM = {"bird_mae_base": 768, "bird_mae_huge": 1280}

MODEL_NAMES = [
    "bird_mae_base",
    pytest.param("bird_mae_huge", marks=pytest.mark.slow),
]


@pytest.fixture(scope="module", params=MODEL_NAMES)
def named_model(request: pytest.FixtureRequest) -> tuple[str, BirdMAEModel]:
    """Build a Bird-MAE backbone from its packaged registry YAML.

    Model is loaded once per module to improve performance. The YAML is read
    directly because other tests clear the global registry.

    Returns:
        tuple[str, BirdMAEModel]: Registry name and the model in embedding mode.
    """
    name = request.param
    yaml_file = resources.files(registry._OFFICIAL_MODELS_PKG) / f"{name}.yml"
    with resources.as_file(yaml_file) as yaml_path:
        spec = registry.load_model_spec_from_yaml(yaml_path)
    model = BirdMAEModel(
        device="cpu",
        audio_config=spec.audio_config,
        return_features_only=True,
        model_id=spec.model_id,
    )
    model.eval()
    return name, model


def test_deterministic_embeddings_regression(named_model: tuple[str, BirdMAEModel]) -> None:
    """Regression test: verify embeddings match expected values for deterministic step signal.

    This test uses a fixed step signal and deterministic settings to ensure
    model outputs remain consistent across runs.
    """
    name, model = named_model

    # Set deterministic behavior
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True, warn_only=True)
    np.random.seed(42)

    # Create deterministic step signal (1 second at 32kHz)
    # First half is -1.0, second half is +1.0
    num_samples = SAMPLE_RATE
    signal = torch.zeros(1, num_samples)
    mid_point = num_samples // 2
    signal[0, :mid_point] = -1.0
    signal[0, mid_point:] = 1.0

    with torch.no_grad():
        embeddings = model.extract_embeddings(signal, aggregation="mean")

    assert embeddings.shape == (1, EXPECTED_EMBEDDING_DIM[name])
    assert not torch.isnan(embeddings).any()

    actual_first_20 = embeddings[0, :20].cpu().numpy().tolist()

    np.testing.assert_allclose(
        actual_first_20,
        EXPECTED_FIRST_20[name],
        rtol=1e-4,
        atol=1e-4,
        err_msg=f"{name} embeddings do not match expected values",
    )


def test_backbone_with_linear_probe(named_model: tuple[str, BirdMAEModel]) -> None:
    """Test attaching a simple linear probe head to the backbone."""
    _, model = named_model

    # Attach a linear probe on top of the last layer
    probe_cfg = ProbeConfig(
        probe_type="linear",
        target_layers=["last_layer"],
        aggregation="mean",
        freeze_backbone=True,
        online_training=True,
    )
    probe = build_probe_from_config(
        probe_config=probe_cfg,
        base_model=model,
        num_classes=3,
        device="cpu",
    )
    probe.eval()

    dummy_input = torch.randn(2, SAMPLE_RATE * 5)
    with torch.no_grad():
        logits = probe(dummy_input)

    assert logits is not None
    assert torch.is_tensor(logits)
    assert logits.shape == (2, 3)
