"""Tests for the fairseq EAT key conversion (no model download needed)."""

import pytest
import torch

from avex.models.eat_hf import (
    fairseq_eat_to_avex_state_dict,
    is_fairseq_eat_state_dict,
    rename_fairseq_eat_key,
)


@pytest.mark.parametrize(
    ("fairseq_key", "expected"),
    [
        ("blocks.0.attn.proj.weight", "model.blocks.0.attn.proj.weight"),
        ("modality_encoders.IMAGE.extra_tokens", "model.extra_tokens"),
        ("modality_encoders.IMAGE.local_encoder.proj.weight", "model.local_encoder.proj.weight"),
        ("modality_encoders.IMAGE.context_encoder.norm.weight", "model.pre_norm.weight"),
        ("modality_encoders.IMAGE.context_encoder.norm.bias", "model.pre_norm.bias"),
        ("model.blocks.0.norm1.bias", "model.blocks.0.norm1.bias"),
    ],
)
def test_rename_fairseq_eat_key(fairseq_key: str, expected: str) -> None:
    """Fairseq keys map to the HuggingFace EATModel names."""
    assert rename_fairseq_eat_key(fairseq_key) == expected


def test_is_fairseq_eat_state_dict() -> None:
    """Only the fairseq layout is detected, not the avex wrapper layout."""
    assert is_fairseq_eat_state_dict({"modality_encoders.IMAGE.extra_tokens": torch.zeros(1)})
    assert not is_fairseq_eat_state_dict({"backbone.model.extra_tokens": torch.zeros(1)})
    assert not is_fairseq_eat_state_dict({"backbone.encoder.layers.0.fc2.weight": torch.zeros(1)})


def test_fairseq_eat_to_avex_state_dict() -> None:
    """Keys get the wrapper prefix; decoder and EMA entries are dropped."""
    weight = torch.randn(2, 2)
    converted = fairseq_eat_to_avex_state_dict(
        {
            "blocks.0.attn.proj.weight": weight,
            "modality_encoders.IMAGE.context_encoder.norm.bias": torch.zeros(2),
            "modality_encoders.IMAGE.decoder.blocks.0.0.weight": torch.zeros(2),
            "modality_encoders.IMAGE.decoder.proj.bias": torch.zeros(2),
            "_ema": torch.zeros(2),
        }
    )

    assert set(converted) == {
        "backbone.model.blocks.0.attn.proj.weight",
        "backbone.model.pre_norm.bias",
    }
    assert converted["backbone.model.blocks.0.attn.proj.weight"] is weight
