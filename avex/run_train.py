"""Training script for representation learning models."""

import json
import logging
import multiprocessing as mp
from datetime import datetime
from pathlib import Path

import torch
import yaml
from alp_data.io import anypath, filesystem_from_path

from avex.configs import RunConfig
from avex.data.dataset import build_dataloaders
from avex.models.get_model import get_model
from avex.training.distributed import (
    get_local_device_index,
    init_distributed,
)
from avex.training.optimisers import (
    get_optimizer,
)
from avex.training.trainer_factory import (
    TrainerFactory,
)
from avex.training.training_utils import (
    build_scheduler,
)
from avex.utils import ExperimentLogger

# Configure multiprocessing
mp.set_start_method("spawn", force=True)


# Configure logging to ensure INFO level logs are visible
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("run_train")


def main(config_path: Path, patches: tuple[str, ...] | None = None) -> None:
    """
    Training entry point.

    Parameters
    ----------
    config_path : Path
        Path to the config file
    patches : tuple[str, ...] | None
        Tuple of config patches in format 'key=value'.

    Raises
    ------
    ValueError
        If ``label_type='multihead'`` is used without a ``multihead_targets`` data transform.
    """

    if patches is None:
        patches = ()
    config = RunConfig.from_sources(yaml_file=str(config_path), cli_args=patches)
    logger.info(f"Loaded config from {config_path}")

    # Initialize distributed training if needed
    local_rank, world_size, is_distributed = init_distributed(
        port=config.distributed_port,
        backend=config.distributed_backend,
    )

    # Get the correct local device index using the improved logic
    if torch.cuda.is_available():
        local_device_index = get_local_device_index()
        torch.cuda.set_device(local_device_index)
        device = torch.device("cuda", local_device_index)
        logger.info(f"Using CUDA device {local_device_index}")
    else:
        local_device_index = 0
        device = torch.device("cpu")
        logger.info("Using CPU device")

    torch.manual_seed(config.seed)

    # 2. Build the dataloaders.
    train_dl, val_dl, _ = build_dataloaders(config, device=device)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    logger.info(
        "Dataset ready: %d training batches / %d validation batches",
        len(train_dl),
        len(val_dl),
    )

    num_labels = len(train_dl.dataset.metadata["label_map"])

    logger.info("Number of labels: %d", num_labels)

    # Enable EAT self-supervised mode when requested
    if config.label_type == "self_supervised":
        # Pydantic models are immutable by default – use copy(update=...)
        config.model_spec = config.model_spec.model_copy(update={"pretraining_mode": True})

    # Perch-2.0-style multi-head training: head sizes and the number of source recordings
    # come from the data (multihead_targets transform) and are recorded in the saved config.
    multihead_meta = train_dl.dataset.metadata.get("multihead")
    if config.label_type == "multihead":
        if not multihead_meta:
            raise ValueError("label_type='multihead' requires a `multihead_targets` transform in the data config")
        extra = dict(config.model_spec.extra_config or {})
        mh_cfg = dict(extra.get("multihead") or {})
        mh_cfg["head_sizes"] = dict(multihead_meta["head_sizes"])
        if mh_cfg.get("source_head", True):
            mh_cfg["num_sources"] = int(multihead_meta["num_sources"])
        else:
            mh_cfg["num_sources"] = 0
        extra["multihead"] = mh_cfg
        config.model_spec = config.model_spec.model_copy(update={"extra_config": extra})
        logger.info(
            "Multi-head targets: head_sizes=%s num_sources=%d labelled rows=%s",
            mh_cfg["head_sizes"],
            mh_cfg["num_sources"],
            multihead_meta.get("stats"),
        )

    # Build the model using the legacy get_model factory for backwards compatibility
    config.model_spec.device = str(device)
    model = get_model(
        config.model_spec,
        num_classes=num_labels,
    ).to(device)
    logger.info("Model → %s parameters", sum(p.numel() for p in model.parameters()))

    # Optional weights-only initialisation (e.g. phase 2 of multi-head training starts from the
    # phase-1 checkpoint with a fresh optimizer/schedule, unlike resume_from_checkpoint).
    init_ckpt = ((config.model_spec.extra_config or {}).get("multihead") or {}).get("init_checkpoint")
    if init_ckpt:
        from avex.utils import universal_torch_load

        state = universal_torch_load(init_ckpt, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        state = {k.removeprefix("module."): v for k, v in state.items()}
        # Heads whose size differs (e.g. a 384-species checkpoint initialising a 48-species run)
        # keep their fresh initialisation.
        own = model.state_dict()
        mismatched = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
        if mismatched:
            logger.warning(
                "init_checkpoint: %d tensors with a different shape are not loaded: %s", len(mismatched), mismatched[:8]
            )
            state = {k: v for k, v in state.items() if k not in mismatched}
        result = model.load_state_dict(state, strict=False)
        logger.info(
            "Initialised weights from %s (missing=%d unexpected=%d)",
            init_ckpt,
            len(result.missing_keys),
            len(result.unexpected_keys),
        )
        if result.missing_keys:
            logger.warning("Missing keys (first 8): %s", result.missing_keys[:8])
        # A pooled species head that the checkpoint does not have starts from the token-level species head: a
        # linear head on the mean feature gives the mean of its per-position logits, a sensible starting point.
        if "species_pooled.weight" in result.missing_keys and "heads.species.weight" in state:
            pooled = getattr(model, "species_pooled", None)
            if pooled is not None and pooled.weight.shape == state["heads.species.weight"].shape:
                pooled.weight.data.copy_(state["heads.species.weight"])
                pooled.bias.data.copy_(state["heads.species.bias"])
                logger.info("species_pooled head initialised from heads.species of the init checkpoint")

    # --------------------------------------------------------------
    # Optional 1st-stage backbone freeze for two-stage fine-tuning
    # --------------------------------------------------------------
    freeze_epochs = getattr(config.training_params, "freeze_backbone_epochs", 0)
    if freeze_epochs > 0 and hasattr(model, "backbone"):
        logger.info("Freezing backbone for the first %d epochs", freeze_epochs)
        for p in model.backbone.parameters():  # type: ignore[attr-defined]
            p.requires_grad = False

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    base_out = anypath(config.output_dir)
    output_dir = base_out / timestamp  # type: ignore[operator]

    if isinstance(output_dir, Path):
        output_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[arg-type]

    config.output_dir = str(output_dir)

    # Save the config
    fs = filesystem_from_path(output_dir)
    with fs.open(str(output_dir / "config.yml"), "w") as f:
        yaml.dump(config.model_dump(mode="json"), f)

    # Save label_map for reference
    label_map = train_dl.dataset.metadata.get("label_map", {})
    if label_map:
        with fs.open(str(output_dir / "label_map.json"), "w") as f:
            json.dump(label_map, f, indent=2)
        logger.info(f"Saved label_map with {len(label_map)} classes to {output_dir / 'label_map.json'}")
    else:
        logger.warning("No label_map found in dataset metadata")
    if multihead_meta:
        with fs.open(str(output_dir / "multihead_label_maps.json"), "w") as f:
            json.dump(multihead_meta["label_maps"], f, indent=2)

    # Create experiment logger
    exp_logger = ExperimentLogger.from_config(config)

    # Create optimizer
    optim = get_optimizer(
        model.parameters(),
        config.training_params,
        fused=bool(((config.model_spec.extra_config or {}).get("multihead") or {}).get("fused_adam", False)),
    )

    # Create scheduler
    total_steps = len(train_dl) * config.training_params.train_epochs
    scheduler = build_scheduler(optim, config, total_steps)

    # Create scaler for mixed precision training
    scaler = None
    if config.training_params.amp:
        from torch.cuda.amp import GradScaler

        scaler = GradScaler()

    # Keep the original config.output_dir which was already set correctly above

    # Create trainer using the factory
    trainer = TrainerFactory.create_trainer(
        model=model,
        optimizer=optim,
        scheduler=scheduler,
        scaler=scaler,
        train_dataloader=train_dl,
        eval_dataloader=val_dl,
        config=config,
        local_rank=local_device_index,
        world_size=world_size,
        is_distributed=is_distributed,
        device=device,
        exp_logger=exp_logger,
        num_classes=num_labels,
        resume_from_checkpoint=getattr(config, "resume_from_checkpoint", None),
    )

    # Train
    trainer.train()
