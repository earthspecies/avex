"""
avex.training.train
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A training loop that supports:

* Multiple training strategies (supervised, CLIP, SSL)
* AMP (fp16 / bf16)
* Gradient‑scaling when using fp16 AMP
* Grad checkpointing for supported models
* Proper no‑grad evaluation
* Checkpointing
* Parameter & metric logging via `ExperimentLogger`
* Distributed training with proper synchronization
* Learning rate scheduling with warmup
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.parallel as parallel
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from avex.configs import RunConfig
from avex.training.checkpoint_manager import (
    CheckpointManager,
)
from avex.training.distributed import (
    cleanup_distributed,
    get_local_device_index,
    is_main_process,
)
from avex.training.metrics_tracker import MetricsTracker
from avex.training.optimisers import get_optimizer
from avex.training.training_strategies import (
    EATSSLStrategy,
    TrainingResult,
    TrainingStrategy,
)
from avex.training.training_utils import build_scheduler
from avex.utils import ExperimentLogger

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Trainer
# --------------------------------------------------------------------------- #
class Trainer:
    """
    Modular trainer using strategy pattern for different training modes.

    This trainer delegates training logic to strategies and uses separate
    components for checkpointing and metrics tracking.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        scaler: Optional[GradScaler],
        train_dataloader: DataLoader,
        eval_dataloader: DataLoader,
        strategy: TrainingStrategy,
        checkpoint_manager: CheckpointManager,
        metrics_tracker: MetricsTracker,
        config: RunConfig,
        device: torch.device,
        local_rank: int,
        world_size: int,
        is_distributed: bool,
        exp_logger: Optional[ExperimentLogger] = None,
        resume_from_checkpoint: Optional[str] = None,
    ) -> None:
        """Initialize the trainer with all components."""
        # Core components
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.device = device
        self.config = config
        self.exp_logger = exp_logger

        # Distributed training info
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_distributed = is_distributed

        # Modular components
        self.strategy = strategy
        self.checkpoint_manager = checkpoint_manager
        self.metrics_tracker = metrics_tracker
        # Speed option multihead.sync_free: per-step metrics stay on the GPU until they are logged.
        if getattr(getattr(strategy, "settings", None), "sync_free", False):
            self.metrics_tracker.lazy = True

        # Setup model for training
        self.model.to(self.device)

        # Enable gradient checkpointing if requested
        if config.training_params.gradient_checkpointing:
            logger.info("Enabling gradient checkpointing for memory optimization")
            try:
                self.model.enable_gradient_checkpointing()
            except NotImplementedError as e:
                logger.warning(f"Could not enable gradient checkpointing: {e}")
            logger.info("gradient checkpointing enabled successfully")

        # Wrap model for distributed training
        self.model = self._wrap_model_for_distributed(self.model)

        # AMP setup
        self.amp_enabled = config.training_params.amp
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[config.training_params.amp_dtype]

        # Training state
        self.best_val_acc = 0.0
        self.start_epoch = 1
        self.global_updates = 0

        # Debug flags
        self._debug_first_forward = False

        # --------------------------- two-stage fine-tuning ----------------------- #
        self.freeze_backbone_epochs: int = getattr(config.training_params, "freeze_backbone_epochs", 0) or 0
        self.second_stage_lr: float | None = getattr(config.training_params, "second_stage_lr", None)
        self.second_stage_warmup_steps: int | None = getattr(config.training_params, "second_stage_warmup_steps", None)
        self._second_stage_active = self.freeze_backbone_epochs == 0  # Already unfrozen

        # Initialize clustering evaluator if enabled
        self.clustering_evaluator = None
        if hasattr(config, "clustering_eval") and config.clustering_eval and config.clustering_eval.enabled:
            from avex.training.clustering_evaluator import (
                ClusteringEvaluator,
            )

            self.clustering_evaluator = ClusteringEvaluator(config.clustering_eval, device)
            logger.info("Clustering evaluation enabled")

        # Load checkpoint if specified
        # Every rank loads the checkpoint: the model is already wrapped in DDP here (DDP only
        # broadcasts weights at wrap time) and each rank keeps its own optimizer state, so loading
        # on rank 0 alone left the other ranks on the initial weights with a fresh optimizer.
        if resume_from_checkpoint:
            self._load_checkpoint(resume_from_checkpoint)

        # Broadcast training state in distributed setting

        self._broadcast_training_state()

        # Log static hyperparameters
        self._log_hyperparameters()

    # ----------------------------- public API ------------------------------ #
    def train(self) -> None:
        """Run the full training loop for the configured number of epochs."""
        try:
            # Optional clustering evaluation before training starts
            if self._should_run_clustering_eval_before_training():
                self._run_clustering_evaluation(epoch=0, is_pre_training=True)

            for epoch in range(self.start_epoch, self.config.training_params.train_epochs + 1):
                # Set epoch for distributed samplers
                self._set_epoch_for_samplers(epoch)

                # Activate 2nd stage if freeze period is over and not yet activated
                if (
                    not self._second_stage_active
                    and self.freeze_backbone_epochs > 0
                    and epoch > self.freeze_backbone_epochs
                ):
                    self._activate_second_stage(current_epoch=epoch)

                # Run training and validation epochs
                train_loss, train_metrics = self._run_epoch(train=True, epoch=epoch)

                # Skip validation if configured
                if self.config.training_params.skip_validation:
                    val_loss, val_metrics = 0.0, {}
                    logger.info(f"[Epoch {epoch:03d}] Skipping validation (skip_validation=True)")
                else:
                    val_loss, val_metrics = self._run_epoch(train=False, epoch=epoch)

                # Optional clustering evaluation
                clustering_metrics = {}
                if self._should_run_clustering_eval(epoch):
                    clustering_metrics = self._run_clustering_evaluation(epoch)

                # Extract primary metric for comparison
                primary_metric_name = self.metrics_tracker.primary_metric_name
                train_acc = train_metrics.get(primary_metric_name, 0.0)
                val_acc = val_metrics.get(primary_metric_name, 0.0)

                # Log and save checkpoints on main process only
                if is_main_process():
                    self._log_epoch_results(
                        epoch,
                        train_loss,
                        train_metrics,
                        val_loss,
                        val_metrics,
                        clustering_metrics,
                    )
                    # Use train_acc for checkpointing when validation is skipped
                    checkpoint_acc = val_acc if not self.config.training_params.skip_validation else train_acc
                    self._handle_checkpointing(epoch, checkpoint_acc)

            # Save final checkpoint
            if is_main_process():
                self._save_final_checkpoint()
        finally:
            # Cleanup
            if self.is_distributed:
                cleanup_distributed()
            if is_main_process() and self.exp_logger:
                self.exp_logger.finalize()

    # --------------------------- internal helpers -------------------------- #
    def _run_epoch(self, *, train: bool, epoch: int) -> tuple[float, Dict[str, float]]:
        """
        Iterate once over the loader using the strategy pattern.

        Returns
        -------
        tuple[float, Dict[str, float]] : mean loss, dict of metric values
        """
        loader = self.train_dataloader if train else self.eval_dataloader

        if train:
            self.model.train()
        else:
            self.model.eval()

        # Reset metrics tracker for new epoch
        self.metrics_tracker.reset_epoch_state()

        context_mgr = torch.enable_grad() if train else torch.no_grad()
        is_main = is_main_process()

        # Opt-in background host->GPU copy of the next batch (audio_config.extra_config.gpu_prefetch).
        src = loader
        if train and self.device.type == "cuda":
            _ax = getattr(getattr(self.config.model_spec, "audio_config", None), "extra_config", None) or {}
            if _ax.get("gpu_prefetch", False):
                from avex.training.prefetch import DevicePrefetcher

                src = DevicePrefetcher(loader, self.device, depth=int(_ax.get("gpu_prefetch_depth", 2)))

        with context_mgr:
            iterator = enumerate(src)
            if is_main:
                iterator = enumerate(
                    tqdm(
                        src,
                        desc=f"{'Train' if train else 'Eval '} Epoch {epoch}",
                        leave=False,
                    )
                )

            # Where does a step's time go? ``wait`` = blocked on the data loader, ``work`` =
            # everything else (transfer, forward, backward, optimiser; loss.item() syncs the GPU).
            import time as _time

            _t_prev = _time.perf_counter()
            _wait = _work = 0.0
            _n_timed = 0
            # Opt-in phase timing / profiler / early stop (env vars, see avex.training.step_timing); off by default.
            from avex.training.step_timing import StepTimer

            _st = StepTimer(self.device) if train else None
            self._step_timer = _st
            for i, batch in iterator:
                _t_got = _time.perf_counter()
                _wait += _t_got - _t_prev
                if _st is not None:
                    _st.step_begin(i + 1)
                if train:
                    self.global_updates += 1
                    # Update EAT SSL teacher *before* forward pass
                    # (match reference behaviour)
                    if isinstance(self.strategy, EATSSLStrategy):
                        self.strategy.update_teacher(self.model, self.global_updates)

                # Debug: Log batch fetch completion
                if is_main and i == 0:
                    logger.info(
                        f"[DEBUG] First batch fetched successfully, "
                        f"batch_size="
                        f"{len(batch['raw_wav']) if 'raw_wav' in batch else 'N/A'}"
                    )

                # Forward pass using strategy
                result = self._forward_with_strategy(batch)

                # Update metrics tracker
                self.metrics_tracker.update_batch_metrics(
                    result.loss,
                    result.metrics_data,
                    result.batch_size,
                    result.additional_metrics,
                )

                if train:
                    # Backward pass and optimization
                    self._backward_step(result.loss)
                    if _st is not None:
                        _st.step_end(i + 1)

                _t_prev = _time.perf_counter()
                _work += _t_prev - _t_got
                _n_timed += 1

                # Periodic logging
                if (i + 1) % self.config.training_params.log_steps == 0 or (i + 1) == len(loader):
                    self._log_batch_progress(i + 1, len(loader))
                    if is_main and _n_timed:
                        logger.info(
                            "[TIMING] %s step %d: data wait %.0f ms/step (%.0f%%), compute %.0f ms/step",
                            "train" if train else "eval",
                            i + 1,
                            1e3 * _wait / _n_timed,
                            100 * _wait / max(_wait + _work, 1e-9),
                            1e3 * _work / _n_timed,
                        )
                        _wait = _work = 0.0
                        _n_timed = 0
                    if _st is not None:
                        _msg = _st.report()
                        if _msg and is_main:
                            logger.info(_msg)
                    _t_prev = _time.perf_counter()
                if _st is not None:
                    _st.maybe_stop(i + 1)

        # Get final epoch metrics
        return self.metrics_tracker.get_epoch_metrics()

    def _forward_with_strategy(self, batch: Dict[str, Any]) -> TrainingResult:
        """Forward pass using the current strategy.

        Returns
        -------
        TrainingResult
            The result of the forward pass including loss and metrics.
        """
        # Move batch to device
        from avex.data.dataset import batch_to_torch

        # Moves tensors to the device; also restores NumpyTransport batches (int16 audio -> float
        # on the device).
        _st = getattr(self, "_step_timer", None) if self.model.training else None
        batch = batch_to_torch(batch, self.device)
        if _st is not None:
            _st.dump(batch)
            _st.mark("h2d")

        # Debug: Log before forward pass
        if is_main_process() and hasattr(self, "_debug_first_forward") and not self._debug_first_forward:
            logger.info("[DEBUG] Starting first forward pass")
            self._debug_first_forward = True

        # Forward pass with AMP
        with autocast(enabled=self.amp_enabled, dtype=self.amp_dtype):
            result = self.strategy.forward(self.model, batch)
        if _st is not None:
            _st.mark("forward")

        # Debug: Log after forward pass
        if (
            is_main_process()
            and hasattr(self, "_debug_first_forward")
            and self._debug_first_forward
            and not hasattr(self, "_debug_first_forward_done")
        ):
            logger.info("[DEBUG] First forward pass completed")
            self._debug_first_forward_done = True

        return result

    def _backward_step(self, loss: torch.Tensor) -> None:
        """Perform backward pass and optimization step."""
        self.optimizer.zero_grad()

        _st = getattr(self, "_step_timer", None)
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if _st is not None:
                _st.mark("backward")
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if _st is not None:
                _st.mark("backward")
            self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()
        if _st is not None:
            _st.mark("optimizer")

    def _log_batch_progress(self, step: int, total_steps: int) -> None:
        """Log batch-level progress."""
        if not is_main_process():
            return

        avg_loss, avg_acc = self.metrics_tracker.get_batch_metrics()
        component_metrics = self.metrics_tracker.get_component_metrics()

        # Build log message
        comp_str = ""
        if component_metrics:
            comp_str = "  " + "  ".join(f"{k}={v:.2f}" for k, v in component_metrics.items())

        logger.info(f"[LOG] Step {step}/{total_steps}: avg_loss={avg_loss:.4f}, avg_acc={avg_acc:.4f}{comp_str}")

        # Log to experiment tracker
        if self.exp_logger:
            metrics_to_log = {
                "loss": avg_loss,
                "acc": avg_acc,
                **component_metrics,
            }
            self.exp_logger.log_metrics(metrics_to_log, step=self.global_updates)

    def _log_epoch_results(
        self,
        epoch: int,
        train_loss: float,
        train_metrics: Dict[str, float],
        val_loss: float,
        val_metrics: Dict[str, float],
        clustering_metrics: Dict[str, float] = None,
    ) -> None:
        """Log epoch-level results."""
        current_lr = self.optimizer.param_groups[0]["lr"]
        primary_metric = self.metrics_tracker.primary_metric_name

        train_acc = train_metrics.get(primary_metric, 0.0)
        val_acc = val_metrics.get(primary_metric, 0.0)

        # Basic log message
        if self.config.training_params.skip_validation:
            # Train-only mode
            log_msg = (
                f"[Epoch {epoch:03d}] "
                f"train_loss={train_loss:.4f}  "
                f"train_{primary_metric}={train_acc:.4f} | "
                f"lr={current_lr:.2e}"
            )
        else:
            # Normal train + validation mode
            log_msg = (
                f"[Epoch {epoch:03d}] "
                f"train_loss={train_loss:.4f}  "
                f"train_{primary_metric}={train_acc:.4f} | "
                f"val_loss={val_loss:.4f}  "
                f"val_{primary_metric}={val_acc:.4f} | "
                f"lr={current_lr:.2e}"
            )

        # Add clustering metrics if available
        if clustering_metrics:
            clustering_str = " | " + " ".join(f"{k}={v:.4f}" for k, v in clustering_metrics.items())
            log_msg += clustering_str

        # Add CLIP-specific metrics if available
        if self.strategy.get_expected_metrics_format() == "clip_accuracy":
            # Comment out unused variable assignment
            # clip_metrics = self.metrics_tracker.get_clip_additional_metrics(
            #     self.model
            # )
            pass
        # Temporarily commented out problematic CLIP metrics section
        # TODO: Fix CLIP metrics logging
        logger.info(log_msg)

        # Log to experiment tracker
        if self.exp_logger:
            train_log_metrics = {
                "loss": train_loss,
                "learning_rate": current_lr,
                **train_metrics,
            }
            self.exp_logger.log_metrics(train_log_metrics, step=epoch, split="train")

            # Only log validation metrics if validation was run
            if not self.config.training_params.skip_validation:
                val_log_metrics = {"loss": val_loss, **val_metrics}
                self.exp_logger.log_metrics(val_log_metrics, step=epoch, split="val")

            # Log clustering metrics separately if available
            if clustering_metrics:
                self.exp_logger.log_metrics(clustering_metrics, step=epoch, split="clustering")

    def _handle_checkpointing(self, epoch: int, val_acc: float) -> None:
        """Handle checkpoint saving logic."""
        # When validation is skipped, we use training accuracy for "best" model tracking
        if self.config.training_params.skip_validation:
            metric_name = "training accuracy"
            metric_for_comparison = val_acc  # This is actually train_acc when validation is skipped
        else:
            metric_name = "validation accuracy"
            metric_for_comparison = val_acc

        # Save best model
        if metric_for_comparison > self.best_val_acc:
            logger.info(f"New best {metric_name}: {metric_for_comparison:.4f} (prev: {self.best_val_acc:.4f})")
            self.best_val_acc = metric_for_comparison
            self._save_checkpoint(epoch, is_best=True)

        # Save periodic checkpoint
        checkpoint_freq = getattr(self.config, "checkpoint_freq", 1)
        if epoch % checkpoint_freq == 0 and epoch != self.config.training_params.train_epochs:
            self._save_checkpoint(epoch)

    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        """Save a checkpoint using the checkpoint manager."""
        unwrapped_model = self._get_unwrapped_model()
        self.checkpoint_manager.save_checkpoint(
            model=unwrapped_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=epoch,
            best_val_acc=self.best_val_acc,
            is_best=is_best,
        )

    def _save_final_checkpoint(self) -> None:
        """Save final checkpoint."""
        unwrapped_model = self._get_unwrapped_model()
        self.checkpoint_manager.save_checkpoint(
            model=unwrapped_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            epoch=self.config.training_params.train_epochs,
            best_val_acc=self.best_val_acc,
            is_final=True,
        )
        # Weight-EMA copy kept by the multi-head strategy (mean teacher): saved next to the final model.
        ema = getattr(self.strategy, "_teacher", None)
        cm = self.checkpoint_manager
        log_dir = getattr(getattr(cm, "experiment_logger", None), "log_dir", None) or getattr(cm, "model_dir", None)
        if ema is not None and log_dir is not None and is_main_process():
            try:
                torch.save({"model_state_dict": ema.state_dict()}, os.path.join(str(log_dir), "final_model_ema.pt"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("could not save EMA weights: %s", exc)

        # Save label_map at the end of training
        self._save_label_map()

    def _save_label_map(self) -> None:
        """Save the label_map from dataset metadata to output directory."""
        if not is_main_process():
            return

        try:
            # Get label_map from train dataloader
            label_map = self.train_dataloader.dataset.metadata.get("label_map", {})
            if label_map:
                # Use the same output directory structure as checkpoints
                from alp_data.io import anypath, filesystem_from_path

                output_dir = anypath(self.config.output_dir)
                label_map_path = output_dir / "label_map.json"
                fs = filesystem_from_path(label_map_path)

                with fs.open(str(label_map_path), "w") as f:
                    json.dump(label_map, f, indent=2)
                logger.info(f"Saved final label_map with {len(label_map)} classes to {label_map_path}")
            else:
                logger.warning("No label_map found in dataset metadata to save")
        except Exception as e:
            logger.error(f"Failed to save label_map: {e}")

    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Load checkpoint using the checkpoint manager."""
        unwrapped_model = self._get_unwrapped_model()
        state = self.checkpoint_manager.load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=unwrapped_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
        )
        self.start_epoch = state["start_epoch"]
        self.best_val_acc = state["best_val_acc"]

    def _broadcast_training_state(self) -> None:
        """Broadcast training state in distributed setting."""
        if not self.is_distributed:
            return

        import torch.distributed as dist

        # Create tensor for broadcasting
        state_tensor = torch.tensor(
            [float(self.start_epoch), self.best_val_acc],
            dtype=torch.float32,
            device=self.device,
        )

        # Broadcast from rank 0
        dist.barrier()
        dist.broadcast(state_tensor, src=0)
        dist.barrier()

        # Update state on non-main processes
        if not is_main_process():
            self.start_epoch = int(state_tensor[0].item())
            self.best_val_acc = state_tensor[1].item()
            logger.info(
                f"Rank {dist.get_rank()}: Synchronized training state - "
                f"start_epoch={self.start_epoch}, best_val_acc={self.best_val_acc:.4f}"
            )

    def _log_hyperparameters(self) -> None:
        """Log static hyperparameters."""
        if not is_main_process() or not self.exp_logger:
            return

        unwrapped_model = self._get_unwrapped_model()
        model_name = unwrapped_model.__class__.__name__

        self.exp_logger.log_params(
            {
                "model_name": model_name,
                "epochs": self.config.training_params.train_epochs,
                "lr": self.config.training_params.lr,
                "batch_size": self.config.training_params.batch_size,
                "loss_fn": self.config.loss_function,
                "optimizer": self.optimizer.__class__.__name__,
                "weight_decay": self.config.training_params.weight_decay,
                "amp": self.amp_enabled,
                "amp_dtype": self.config.training_params.amp_dtype,
                "distributed": self.is_distributed,
                "world_size": self.world_size,
                "gradient_checkpointing": (self.config.training_params.gradient_checkpointing),
                "scheduler": getattr(self.config.scheduler, "name", "none"),
                "warmup_steps": getattr(self.config.scheduler, "warmup_steps", 0),
                "min_lr": getattr(self.config.scheduler, "min_lr", 0),
                "checkpoint_freq": getattr(self.config, "checkpoint_freq", 1),
            }
        )

    def _wrap_model_for_distributed(self, model: nn.Module) -> nn.Module:
        """Wrap model with DistributedDataParallel if needed.

        Returns
        -------
        nn.Module
            The model wrapped with DDP if distributed training is enabled.
        """
        if not self.is_distributed:
            return model

        logger.info(f"Wrapping model with DDP on rank {self.local_rank}")

        model_device = self.device
        if model_device.type == "cuda":
            # Use SLURM-aware device index
            device_index = get_local_device_index()
            logger.info(f"Using CUDA device index {device_index} for DDP")
            # Opt-in DDP settings (model_spec.extra_config.multihead.ddp; speed only, gradients are unchanged):
            #   gradient_as_bucket_view - gradients live in the all-reduce buckets (no copy in and out);
            #   bucket_cap_mb           - bucket size (default 25);
            #   find_unused_parameters  - default true (as before).
            _ddp = (((self.config.model_spec.extra_config or {}).get("multihead") or {}).get("ddp") or {})
            _kw = {}
            if _ddp.get("gradient_as_bucket_view"):
                _kw["gradient_as_bucket_view"] = True
            if _ddp.get("bucket_cap_mb"):
                _kw["bucket_cap_mb"] = float(_ddp["bucket_cap_mb"])
            if _ddp:
                logger.info("DDP options: %s", _ddp)
            wrapped_model = parallel.DistributedDataParallel(
                model,
                device_ids=[device_index],
                output_device=device_index,
                broadcast_buffers=False,  # Avoid sync issues with dynamic buffers
                find_unused_parameters=bool(_ddp.get("find_unused_parameters", True)),
                **_kw,
            )
        else:
            # For CPU or when device index is None
            logger.info("Using CPU or auto-detect for DDP")
            wrapped_model = parallel.DistributedDataParallel(
                model,
                broadcast_buffers=False,
                # Don't use find_unused_parameters when using _set_static_graph
                find_unused_parameters=(not self.config.training_params.gradient_checkpointing),
            )

        if self.config.training_params.gradient_checkpointing:
            logger.info("Setting static graph for DDP due to gradient checkpointing")
            wrapped_model._set_static_graph()

        return wrapped_model

    def _get_unwrapped_model(self) -> nn.Module:
        """Get unwrapped model for checkpointing.

        Returns
        -------
        nn.Module
            The unwrapped model (without DDP wrapper).
        """
        if isinstance(self.model, parallel.DistributedDataParallel):
            return self.model.module
        return self.model

    def _set_epoch_for_samplers(self, epoch: int) -> None:
        """Set epoch for distributed samplers."""
        if not self.is_distributed:
            return

        # Set epoch for distributed samplers
        if hasattr(self.train_dataloader.sampler, "set_epoch"):
            self.train_dataloader.sampler.set_epoch(epoch)
        if hasattr(self.eval_dataloader.sampler, "set_epoch"):
            self.eval_dataloader.sampler.set_epoch(epoch)

    def _should_run_clustering_eval_before_training(self) -> bool:
        """Check if clustering evaluation should run before training starts.

        Returns
        -------
        bool
            True if clustering evaluation should run before training.
        """
        if not self.clustering_evaluator:
            return False
        return self.clustering_evaluator.config.run_before_training

    def _should_run_clustering_eval(self, epoch: int) -> bool:
        """Check if clustering evaluation should run this epoch.

        Returns
        -------
        bool
            True if clustering evaluation should run this epoch.
        """
        if not self.clustering_evaluator:
            return False
        return epoch % self.clustering_evaluator.config.frequency == 0

    def _run_clustering_evaluation(self, epoch: int, is_pre_training: bool = False) -> Dict[str, float]:
        """Run clustering evaluation.

        Returns
        -------
        Dict[str, float]
            Dictionary containing clustering evaluation metrics.
        """
        if not is_main_process():
            return {}

        if is_pre_training:
            logger.info("Running clustering evaluation before training starts")
        else:
            logger.info(f"Running clustering evaluation at epoch {epoch}")

        # Choose dataloader based on config
        dataloader = (
            self.eval_dataloader if self.clustering_evaluator.config.use_validation_set else self.train_dataloader
        )

        # Get unwrapped model for evaluation
        model = self._get_unwrapped_model()

        try:
            clustering_metrics = self.clustering_evaluator.evaluate(model, dataloader, epoch)

            # Log clustering metrics to experiment logger
            if clustering_metrics and self.exp_logger:
                step = epoch if not is_pre_training else 0
                split = "clustering_pre" if is_pre_training else "clustering"
                self.exp_logger.log_metrics(clustering_metrics, step=step, split=split)

            return clustering_metrics
        except Exception as e:
            logger.error(f"Clustering evaluation failed: {e}")
            return {}

    def _activate_second_stage(self, *, current_epoch: int) -> None:
        """Unfreeze backbone and rebuild optimiser/scheduler."""

        logger.info(
            (
                "[Two-stage] Freezing period finished at epoch %d – "
                "unfreezing backbone and resetting optimiser/scheduler"
            ),
            current_epoch,
        )

        # Unfreeze backbone parameters
        if hasattr(self.model, "backbone"):
            for p in self.model.backbone.parameters():  # type: ignore[attr-defined]
                p.requires_grad = True
        else:
            logger.warning("Model has no attribute 'backbone'; skipping unfreeze")

        # ------------------------------------------------------------------
        # Re-initialise optimiser with full parameter set
        # ------------------------------------------------------------------
        new_lr = (
            self.second_stage_lr if self.second_stage_lr is not None else float(self.config.training_params.lr) * 0.1
        )
        # Mutate config in-place so downstream logging & saves reflect change
        self.config.training_params.lr = new_lr

        # Build fresh optimiser
        self.optimizer = get_optimizer(self.model.parameters(), self.config.training_params)

        # ------------------------------------------------------------------
        # Re-create LR scheduler with (optional) new warm-up
        # ------------------------------------------------------------------
        remaining_epochs = self.config.training_params.train_epochs - current_epoch + 1
        total_steps = len(self.train_dataloader) * remaining_epochs

        if self.second_stage_warmup_steps is not None:
            self.config.scheduler.warmup_steps = self.second_stage_warmup_steps

        self.scheduler = build_scheduler(self.optimizer, self.config, total_steps)

        # Mark stage as active (only once)
        self._second_stage_active = True
        logger.info(
            "[Two-stage] Second stage optimiser initialised: lr=%s, warmup_steps=%s",
            new_lr,
            self.config.scheduler.warmup_steps,
        )
