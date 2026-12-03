"""Tests for the BirdNET model (TensorFlow wrapper)."""

import pytest
import torch

from avex.models.birdnet import Model as BirdNetModel


@pytest.fixture(scope="session")
def birdnet_model() -> BirdNetModel:
    """Create a BirdNET model for testing (session-scoped, shared across tests).

    Returns:
        BirdNetModel: A configured BirdNET model for testing.
    """
    return BirdNetModel(num_classes=10, device="cpu")


@pytest.fixture(scope="session")
def birdnet_model_no_classifier() -> BirdNetModel:
    """Create a BirdNET model without classifier for testing (session-scoped).

    Returns:
        BirdNetModel: A configured BirdNET model without classifier.
    """
    return BirdNetModel(num_classes=None, device="cpu")


@pytest.fixture
def audio_input() -> torch.Tensor:
    """Create realistic audio input tensor - 5 seconds at 48kHz.

    Returns:
        torch.Tensor: Audio input tensor with shape (2, 240000).
    """
    return torch.randn(2, 48000 * 5)


def test_birdnet_model_initialization(birdnet_model: BirdNetModel) -> None:
    """Test BirdNET model initialization."""
    assert birdnet_model.num_classes == 10
    assert birdnet_model.num_species > 0
    assert birdnet_model.classifier is not None
    assert birdnet_model.classifier.in_features == birdnet_model.num_species
    assert birdnet_model.classifier.out_features == 10


def test_birdnet_model_no_classifier(birdnet_model_no_classifier: BirdNetModel) -> None:
    """Test BirdNET model without classifier."""
    assert birdnet_model_no_classifier.num_classes is None
    assert birdnet_model_no_classifier.classifier is None


def test_extract_embeddings_aggregations(birdnet_model: BirdNetModel, audio_input: torch.Tensor) -> None:
    """Test extract_embeddings with different aggregation methods."""
    # Test mean aggregation
    result_mean = birdnet_model.extract_embeddings(x=audio_input, aggregation="mean")
    assert isinstance(result_mean, torch.Tensor)
    assert result_mean.shape == (2, 1024)
    assert not torch.isnan(result_mean).any()
    assert not torch.isinf(result_mean).any()

    # Test max aggregation
    result_max = birdnet_model.extract_embeddings(x=audio_input, aggregation="max")
    assert isinstance(result_max, torch.Tensor)
    assert result_max.shape == (2, 1024)
    assert not torch.isnan(result_max).any()

    # Test none aggregation (for sequence probes)
    result_none = birdnet_model.extract_embeddings(x=audio_input, aggregation="none")
    assert isinstance(result_none, list)
    assert len(result_none) == 2
    for item in result_none:
        assert item.dim() == 3
        assert item.shape[2] == 1024
        assert not torch.isnan(item).any()

    # Test cls_token aggregation
    result_cls = birdnet_model.extract_embeddings(x=audio_input, aggregation="cls_token")
    assert isinstance(result_cls, torch.Tensor)
    assert result_cls.shape == (2, 1024)


def test_extract_embeddings_dict_input(birdnet_model: BirdNetModel) -> None:
    """Test extract_embeddings with dictionary input."""
    dict_input = {"raw_wav": torch.randn(2, 48000 * 5)}
    result = birdnet_model.extract_embeddings(x=dict_input, aggregation="mean")
    assert isinstance(result, torch.Tensor)
    assert result.shape == (2, 1024)
    assert not torch.isnan(result).any()


def test_extract_embeddings_invalid_aggregation(birdnet_model: BirdNetModel, audio_input: torch.Tensor) -> None:
    """Test extract_embeddings with invalid aggregation method."""
    with pytest.raises(ValueError, match="Unsupported aggregation method"):
        birdnet_model.extract_embeddings(x=audio_input, aggregation="invalid_method")


def test_forward_method(
    birdnet_model: BirdNetModel,
    birdnet_model_no_classifier: BirdNetModel,
    audio_input: torch.Tensor,
) -> None:
    """Test the forward method with and without classifier."""
    # With classifier
    result = birdnet_model.forward(audio_input)
    assert isinstance(result, torch.Tensor)
    assert result.shape == (2, 10)
    assert not torch.isnan(result).any()
    assert not torch.isinf(result).any()

    # Without classifier
    result_no_clf = birdnet_model_no_classifier.forward(audio_input)
    assert isinstance(result_no_clf, torch.Tensor)
    assert result_no_clf.shape == (2, birdnet_model_no_classifier.num_species)
    assert not torch.isnan(result_no_clf).any()


def test_stereo_input_is_downmixed_to_mono(birdnet_model_no_classifier: BirdNetModel) -> None:
    """Multi-channel (B, C, N) input is downmixed to mono, matching an averaged (B, N) input."""
    torch.manual_seed(0)
    n = 48000 * 5
    left = torch.randn(1, n)
    right = torch.roll(left, shifts=1000, dims=-1)
    stereo = torch.stack([left, right], dim=1)  # (1, 2, N)
    mono_downmix = (left + right) / 2  # (1, N)

    emb_stereo = birdnet_model_no_classifier.extract_embeddings(stereo, aggregation="mean")
    emb_mono = birdnet_model_no_classifier.extract_embeddings(mono_downmix, aggregation="mean")

    assert emb_stereo.shape == (1, 1024)
    assert torch.allclose(emb_stereo, emb_mono, atol=1e-5)

    # Duplicated-channel stereo must equal the single mono channel
    dup = left.unsqueeze(1).repeat(1, 2, 1)  # (1, 2, N)
    emb_dup = birdnet_model_no_classifier.extract_embeddings(dup, aggregation="mean")
    emb_single = birdnet_model_no_classifier.extract_embeddings(left, aggregation="mean")
    assert torch.allclose(emb_dup, emb_single, atol=1e-5)


def test_species_mapping(birdnet_model: BirdNetModel) -> None:
    """Test species index mapping methods."""
    species_name = birdnet_model.idx_to_species(0)
    assert isinstance(species_name, str)
    assert len(species_name) > 0

    idx = birdnet_model.species_to_idx(species_name)
    assert idx == 0

    with pytest.raises(LookupError):
        birdnet_model.species_to_idx("invalid_species_that_does_not_exist_12345")


def test_return_features_only() -> None:
    """Test return_features_only parameter handling."""
    # return_features_only=True should set num_classes to None
    model = BirdNetModel(return_features_only=True, device="cpu")
    assert model.return_features_only is True
    assert model.num_classes is None
    assert model.classifier is None

    # return_features_only=False with explicit num_classes
    model2 = BirdNetModel(return_features_only=False, num_classes=20, device="cpu")
    assert model2.return_features_only is False
    assert model2.num_classes == 20
    assert model2.classifier is not None

    # return_features_only=True overrides num_classes
    model3 = BirdNetModel(return_features_only=True, num_classes=50, device="cpu")
    assert model3.num_classes is None


def test_online_linear_probe_on_birdnet(birdnet_model_no_classifier: BirdNetModel) -> None:
    """Regression for issue #215: an online probe can be attached to the ONNX wrapper."""
    from avex.configs import ProbeConfig
    from avex.models.probes.utils.factory import build_probe_from_config

    cfg = ProbeConfig(probe_type="linear", target_layers=["last_layer"], aggregation="mean", freeze_backbone=True)
    probe = build_probe_from_config(
        cfg, num_classes=3, device="cpu", base_model=birdnet_model_no_classifier, target_length=48000 * 3
    )
    out = probe(torch.randn(2, 48000 * 3))
    assert out.shape == (2, 3)


def test_registered_in_load_model() -> None:
    """Regression for the registry half of #208: ``load_model("birdnet")`` works."""
    from avex.models.utils.load import load_model
    from avex.models.utils.registry import initialize_registry

    initialize_registry()  # other tests clear the registry; re-populate from the packaged YAMLs
    model = load_model("birdnet", device="cpu")
    assert isinstance(model, BirdNetModel)
    assert model.register_hooks_for_layers(["last_layer"]) == [BirdNetModel.SINGLE_OUTPUT_LAYER]
    assert model.extract_embeddings(torch.randn(1, 48000 * 3), freeze_backbone=True).shape == (1, 1024)


def test_warns_once_when_unfreezing(
    birdnet_model_no_classifier: BirdNetModel, caplog: pytest.LogCaptureFixture
) -> None:
    """``freeze_backbone=False`` cannot train an ONNX backbone; say so, once per model."""
    audio = torch.randn(1, 48000 * 3)
    with caplog.at_level("WARNING", logger="avex.models.utils.onnx_runtime"):
        birdnet_model_no_classifier.extract_embeddings(audio, freeze_backbone=False)
        birdnet_model_no_classifier.extract_embeddings(audio, freeze_backbone=False)
    assert caplog.text.count("freeze_backbone=False has no effect on BirdNet") == 1
