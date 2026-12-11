import numpy as np
import pytest
import torch

from avex.configs import ProbeConfig
from avex.models.eat_hf import Model as EATHFModel
from avex.models.probes.utils import build_probe_from_config
from tests.utils.test_utils import create_cleanup_hooks_fixture


class TestEATHFModel:
    """Test suite for EAT HF model embedding extraction functionality."""

    @pytest.fixture(scope="class")
    def eat_model(self) -> EATHFModel:
        """Create a real EAT HF model for testing.

        Model is loaded once per test class to improve performance.

        Returns:
            EATHFModel: A configured EAT HF model for testing.
        """
        model = EATHFModel(device="cpu", return_features_only=True)
        return model

    # Cleanup hooks after each test using shared utility
    cleanup_hooks = create_cleanup_hooks_fixture(model_fixture_name="eat_model")

    def test_deterministic_embeddings_regression(self, eat_model: EATHFModel) -> None:
        """Regression test: verify embeddings match expected values for deterministic step signal.

        This test uses a fixed step signal and deterministic settings to ensure
        model outputs remain consistent across runs.
        """
        # Set deterministic behavior
        torch.manual_seed(42)
        torch.use_deterministic_algorithms(True, warn_only=True)
        np.random.seed(42)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Create deterministic step signal (1 second at 16kHz)
        # First half is -1.0, second half is +1.0
        num_samples = 16000
        signal = torch.zeros(1, num_samples)
        mid_point = num_samples // 2
        signal[0, :mid_point] = -1.0
        signal[0, mid_point:] = 1.0

        # Ensure model is in eval mode
        eat_model.eval()

        layer_name = "backbone.model.blocks.0.attn.proj"
        eat_model.register_hooks_for_layers([layer_name])
        with torch.no_grad():
            embeddings = eat_model.extract_embeddings(signal, aggregation="mean")
        eat_model.deregister_all_hooks()

        assert embeddings.shape == (1, 768)

        # Expected first 20 values (captured with seed=42)
        expected_first_20 = [
            -0.005331119056791067,
            0.019215770065784454,
            0.010727855376899242,
            -0.021017663180828094,
            -0.009527741931378841,
            -0.008486518636345863,
            -0.008525661192834377,
            0.028633512556552887,
            -0.0014809002168476582,
            0.030503854155540466,
            0.032870128750801086,
            -0.01178885716944933,
            -0.0075943125411868095,
            0.011935802176594734,
            0.006205976475030184,
            0.02783338539302349,
            0.015891728922724724,
            0.0024817485827952623,
            0.023262521252036095,
            -0.003005805192515254,
        ]

        actual_first_20 = embeddings[0, :20].cpu().numpy().tolist()

        # Use rtol=1e-5, atol=1e-5 for floating point comparison
        np.testing.assert_allclose(
            actual_first_20,
            expected_first_20,
            rtol=1e-5,
            atol=1e-5,
            err_msg="EAT embeddings do not match expected values",
        )

    def test_backbone_with_linear_probe(self, eat_model: EATHFModel) -> None:
        """Test attaching a simple linear probe head to the backbone."""
        eat_model.eval()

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
            base_model=eat_model,
            num_classes=3,
            device="cpu",
        )
        probe.eval()

        dummy_input = torch.randn(2, 16000 * 5)
        with torch.no_grad():
            logits = probe(dummy_input)

        assert logits is not None
        assert torch.is_tensor(logits)
        assert logits.shape == (2, 3)
