"""Training strategy for the Perch-2.0-style multi-head model (arXiv 2508.04665).

Per batch it

1. mixes ``N = BetaBinomial(n, alpha, beta) + 1`` signals per example with symmetric
   Dirichlet weights and renormalises the gain (multi-hot targets, not weighted ones);
2. computes a softmax cross-entropy per head with uniform ``1/k`` targets over the example's
   target classes, masking examples that carry no label for that head (AudioSet clips have no
   species / call-type / life-stage label; species clips have no AudioSet label; most species
   clips have no call-type or life-stage label);
3. adds the prototype head's loss + orthogonality loss, the source-prediction loss and, in
   phase 2, the self-distillation loss (prototype predictions as soft targets for the linear
   species head).

All settings live under ``model_spec.extra_config["multihead"]`` (see ``MultiHeadSettings``).
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from avex.training.step_timing import rf
from avex.training.training_strategies import TrainingResult, TrainingStrategy

logger = logging.getLogger(__name__)

# Paper values (phase 1): source 0.11; (phase 2): distill 4.22, source 0.
# The orthogonality weight and the call-type / life-stage / AudioSet weights are our choices.
DEFAULT_LOSS_WEIGHTS: Dict[str, float] = {
    "species": 1.0,
    "proto": 1.0,
    "ortho": 1.0,
    "source": 0.11,
    "distill": 0.0,
    # Second species head on the mean-pooled embedding (multihead.species_pooled_head; off by default).
    "species_pooled": 0.0,
    # Mean teacher (off by default): consistency with an EMA copy of the model, see MultiHeadSettings.
    "mt_logit": 0.0,
    "cola": 0.0,
    # KoLeo regulariser (DINOv2: 0.1): spreads the L2-normalised embeddings within the batch,
    # -mean(log(distance to the nearest other embedding)).
    "koleo": 0.0,
    # Fine-grained (species x call type) head, only present with data option fine_labels.
    "fine": 0.5,
    "mt_embed": 0.0,
    "audioset": 1.0,
    "calltype": 0.5,
    "lifestage": 0.5,
    # Masked log-mel reconstruction through the optional decoder (multihead.recon block, see MultiHeadSettings).
    "recon": 0.0,
    # Teacher->student distillation from a separately trained, frozen model (multihead.kd block, see
    # MultiHeadSettings): species-logit distillation and embedding distillation. Off by default.
    "kd_logit": 0.0,
    "kd_embed": 0.0,
    # Frame-level distillation (both models with species_pool lme): per-time-frame species logits of the student
    # against the teacher's, time-pooled to the student's frame rate.
    "kd_frame": 0.0,
}
# How a head treats a mix whose components are not all labelled for that head:
#   any -> train on the labelled components' classes;  all -> mask the example.
DEFAULT_MIX_RULES: Dict[str, str] = {
    "species": "any",
    "proto": "any",
    "audioset": "any",
    "source": "any",
    "calltype": "all",
    "lifestage": "all",
    "fine": "any",
}


@dataclass
class MultiHeadSettings:
    """Settings parsed from ``model_spec.extra_config["multihead"]``."""

    loss_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_LOSS_WEIGHTS))
    mix_rules: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MIX_RULES))
    # Loss of the species heads (linear + prototype): "softmax" (Perch 2.0: cross-entropy with
    # uniform 1/k targets) or "bce" (independent sigmoids on the multi-hot target, the BirdSet
    # convention; summed over classes, averaged over examples).
    species_loss: str = "softmax"
    # Loss of the optional pooled species head (output "species_pooled"): "softmax" (Perch 2.0) or "bce".
    pooled_species_loss: str = "softmax"
    # Student of the phase-2 self-distillation: "species" (default) or "species_pooled" (the prototype soft
    # targets then train the head on the mean-pooled embedding, so the gradient passes through that embedding).
    distill_target: str = "species"
    # Random gain before mixing: with probability gain_prob scale an example by U(gain_db) dB.
    gain_prob: float = 0.0
    gain_db: Tuple[float, float] = (-18.0, 6.0)
    # Channel augmentations on the GPU, applied per example before mixing (so each mixed component gets its own):
    #   lowpass - with probability p remove everything above a random cut-off (log-uniform in hz), as distance and
    #             cheap recorders do; reverb - with probability p convolve with a synthetic exponentially decaying
    #             noise tail of random RT60 (seconds), then restore the original level.
    lowpass_prob: float = 0.0
    lowpass_hz: Tuple[float, float] = (2500.0, 12000.0)
    reverb_prob: float = 0.0
    reverb_rt60: Tuple[float, float] = (0.2, 1.2)
    # Same-recording contrastive loss (loss_weights.cola): on 10 s training batches the two 5 s halves of each
    # unmixed clip are embedded separately and must find each other among the batch (InfoNCE on the embedding).
    cola_temp: float = 0.1
    # Species BCE variants: weight of the unlisted classes on pseudolabelled soundscape items (1 = plain negatives,
    # 0 = positive-only pseudolabels), and asymmetric focusing of negatives (0 = off; Ridnik et al. use 4).
    ss_neg_weight: float = 1.0
    asl_gamma_neg: float = 0.0
    asl_margin: float = 0.05
    # Recordist-listed background species in the BCE species loss: none | mask | soft | positive.
    bg_listed_mode: str = "none"
    bg_listed_value: float = 0.5
    # Switch mixup off after this many training steps (None = never), e.g. for the last 20%.
    mixup_off_after_step: Optional[int] = None
    mixup_n: int = 2
    mixup_alpha: float = 91.3
    mixup_beta: float = 100.0
    mixup_omega: float = 1.0
    # Mean teacher: an EMA copy of the model sees the UNMIXED clips (eval mode, no dropout or
    # SpecAugment). loss_weights.mt_logit: the student's species logits on the mixed input are
    # trained towards the union (max over mix components) of the teacher's sigmoid outputs, on
    # every example, labelled or not. loss_weights.mt_embed: 1 - cosine between the student
    # embedding of the mix and the weight-averaged teacher embeddings of its components.
    # Both weights ramp linearly from 0 over mt_ramp_steps.
    mt_ema: float = 0.99
    mt_ramp_steps: int = 500
    # mean_teacher.track: keep the EMA weights even with both loss weights at 0 (weight-EMA evaluation only).
    mt_track: bool = False
    # Stabilisers for large label spaces (all off by default; see runs/perch2/fast/BACKLOG.md, 27 Nov):
    #   label_floor - the teacher target never goes below the example's own labels / soundscape pseudolabels
    #                 (otherwise an unsure teacher pushes the student's logit for the labelled class down);
    #   topk        - only the teacher's k most probable classes per example (plus the labelled ones) are trained;
    #   cap_ratio   - the mean-teacher term is scaled so it never exceeds cap_ratio x the species loss;
    #   start_step  - no mean-teacher loss before this step (the ramp starts there).
    mt_label_floor: bool = False
    mt_topk: int = 0
    mt_cap_ratio: float = 0.0
    mt_start_step: int = 0
    # Masked reconstruction (loss_weights.recon; the decoder is built by the model from the same
    # multihead.recon block: mode none|same|separate, mask_ratio, patch, tap, hidden, norm_pix):
    #   recon_mode   - "same": the supervised input is patch-masked and reconstructed on the same pass;
    #                  "none": plain auto-encoding of the input; "separate": an extra pass on a masked view;
    #   recon_target - "mix": the log-mel of the (mixed) model input; "clean": of the example's own unmixed clip.
    recon_mode: str = "off"
    recon_target: str = "mix"
    # Teacher->student distillation (loss_weights.kd_logit / kd_embed; multihead.kd block). The teacher is a finished
    # multi-head run (any backbone, e.g. XenoMAE) with the SAME species label map, loaded frozen in eval mode from
    # kd_run/{config.yml, kd_ckpt}. It sees exactly the student's (mixed, augmented) input ("consistent teaching").
    #   kd_logit - species head: BCE of the student's sigmoid(logit / T) against the teacher's sigmoid(logit / T)
    #              (softmax species loss: KL of the softmaxes, x T^2), every example, labelled or not;
    #   kd_embed - embed "rel": KL between the rows of the batch similarity matrices (batch-centred, L2-normalised
    #              embeddings, softmax at kd_embed_temp, diagonal excluded) -- shapes the student's own embedding;
    #              embed "cos": 1 - cosine(kd_proj(student embedding), teacher embedding) (needs kd.proj_dim).
    kd_run: Optional[str] = None
    kd_ckpt: str = "final_model.pt"
    kd_temp: float = 1.0
    kd_embed_mode: str = "rel"
    kd_embed_temp: float = 0.1
    kd_compile: bool = True
    # Speed only (multihead.sync_free, default off): no host<->GPU synchronisation inside a training step
    # (metrics kept as GPU tensors until the log interval, masked means instead of boolean indexing).
    sync_free: bool = False
    # Speed only (multihead.compile_heads, default off): torch.compile the prototype head and the orthogonality
    # loss (unfused elementwise work around large tensors; ~2x faster for those parts at 14.7k species).
    compile_heads: bool = False

    @classmethod
    def from_dict(cls, cfg: Optional[Dict[str, Any]]) -> "MultiHeadSettings":
        """Build settings from a (possibly partial) dict.

        Returns
        -------
        MultiHeadSettings
            Settings with defaults filled in.

        Raises
        ------
        ValueError
            If an unknown loss weight or mix rule is given.
        """
        cfg = dict(cfg or {})
        out = cls()
        for key, default in (("loss_weights", DEFAULT_LOSS_WEIGHTS), ("mix_rules", DEFAULT_MIX_RULES)):
            given = cfg.get(key) or {}
            unknown = set(given) - set(default)
            if unknown:
                raise ValueError(f"Unknown {key} entries: {sorted(unknown)}")
            getattr(out, key).update(given)
        bad = {k: v for k, v in out.mix_rules.items() if v not in ("any", "all")}
        if bad:
            raise ValueError(f"mix_rules must be 'any' or 'all', got {bad}")
        bg = cfg.get("bg_listed") or {}
        out.bg_listed_mode = str(bg.get("mode", out.bg_listed_mode))
        out.bg_listed_value = float(bg.get("value", out.bg_listed_value))
        if out.bg_listed_mode not in ("none", "mask", "soft", "positive"):
            raise ValueError(f"bg_listed.mode must be none|mask|soft|positive, got {out.bg_listed_mode!r}")
        off = (cfg.get("mixup") or {}).get("off_after_step")
        out.mixup_off_after_step = int(off) if off is not None else None
        out.species_loss = str(cfg.get("species_loss", out.species_loss))
        if out.species_loss not in ("softmax", "bce"):
            raise ValueError(f"species_loss must be 'softmax' or 'bce', got {out.species_loss!r}")
        out.pooled_species_loss = str(cfg.get("pooled_species_loss", out.pooled_species_loss))
        out.distill_target = str(cfg.get("distill_target", out.distill_target))
        if out.pooled_species_loss not in ("softmax", "bce") or out.distill_target not in ("species", "species_pooled"):
            raise ValueError("pooled_species_loss must be softmax|bce and distill_target species|species_pooled")
        gain = cfg.get("gain") or {}
        out.gain_prob = float(gain.get("prob", out.gain_prob))
        out.gain_db = tuple(gain.get("db", out.gain_db))
        lp = cfg.get("lowpass") or {}
        out.lowpass_prob = float(lp.get("prob", out.lowpass_prob))
        out.lowpass_hz = tuple(lp.get("hz", out.lowpass_hz))
        rv = cfg.get("reverb") or {}
        out.reverb_prob = float(rv.get("prob", out.reverb_prob))
        out.reverb_rt60 = tuple(rv.get("rt60", out.reverb_rt60))
        out.cola_temp = float((cfg.get("cola") or {}).get("temp", out.cola_temp))
        out.ss_neg_weight = float(cfg.get("ss_neg_weight", out.ss_neg_weight))
        asl = cfg.get("asl") or {}
        out.asl_gamma_neg = float(asl.get("gamma_neg", out.asl_gamma_neg))
        out.asl_margin = float(asl.get("margin", out.asl_margin))
        mix = cfg.get("mixup") or {}
        out.mixup_n = int(mix.get("n", out.mixup_n))
        out.mixup_alpha = float(mix.get("alpha", out.mixup_alpha))
        out.mixup_beta = float(mix.get("beta", out.mixup_beta))
        out.mixup_omega = float(mix.get("omega", out.mixup_omega))
        mt = cfg.get("mean_teacher") or {}
        out.mt_ema = float(mt.get("ema", out.mt_ema))
        out.mt_ramp_steps = int(mt.get("ramp_steps", out.mt_ramp_steps))
        out.mt_track = bool(mt.get("track", out.mt_track))
        out.mt_label_floor = bool(mt.get("label_floor", out.mt_label_floor))
        out.mt_topk = int(mt.get("topk", out.mt_topk))
        out.mt_cap_ratio = float(mt.get("cap_ratio", out.mt_cap_ratio))
        out.mt_start_step = int(mt.get("start_step", out.mt_start_step))
        rc = cfg.get("recon") or {}
        if rc:
            out.recon_mode = str(rc.get("mode", "same"))
            out.recon_target = str(rc.get("target", "mix"))
            if out.recon_mode not in ("off", "none", "same", "separate") or out.recon_target not in ("mix", "clean"):
                raise ValueError(f"recon.mode must be off|none|same|separate and recon.target mix|clean, got {rc}")
        kd = cfg.get("kd") or {}
        if kd:
            out.kd_run = kd.get("run", out.kd_run)
            out.kd_ckpt = str(kd.get("ckpt", out.kd_ckpt))
            out.kd_temp = float(kd.get("temperature", out.kd_temp))
            out.kd_embed_mode = str(kd.get("embed", out.kd_embed_mode))
            out.kd_embed_temp = float(kd.get("embed_temp", out.kd_embed_temp))
            out.kd_compile = bool(kd.get("compile", out.kd_compile))
            if out.kd_embed_mode not in ("rel", "cos"):
                raise ValueError(f"kd.embed must be rel|cos, got {out.kd_embed_mode!r}")
        out.sync_free = bool(cfg.get("sync_free", out.sync_free))
        out.compile_heads = bool(cfg.get("compile_heads", out.compile_heads))
        kd_on = any(out.loss_weights.get(k, 0) for k in ("kd_logit", "kd_embed", "kd_frame"))
        if kd_on and not out.kd_run:
            raise ValueError("loss_weights.kd_logit / kd_embed need multihead.kd.run (the teacher's run directory)")
        return out


def load_kd_teacher(run_dir: str, ckpt: str, device: torch.device, compile_encoder: bool = True) -> nn.Module:
    """Build a finished multi-head run's model from its saved config and load its weights, frozen, in eval mode.

    The training-only parts (source head, prototype head) are not built.

    Returns
    -------
    nn.Module
        The teacher model.

    Raises
    ------
    RuntimeError
        If the checkpoint does not cover the teacher's encoder and heads.
    """
    import yaml

    import avex.data.multihead_targets  # noqa: F401 - registers the transform named in the saved data config
    from avex.configs import RunConfig
    from avex.models.get_model import get_model

    run_dir = os.path.expanduser(run_dir)
    if not os.path.exists(os.path.join(run_dir, "config.yml")):  # a run's parent dir: take the latest run
        subs = sorted(d for d in os.listdir(run_dir) if os.path.exists(os.path.join(run_dir, d, "config.yml")))
        run_dir = os.path.join(run_dir, subs[-1])
    raw = yaml.safe_load(open(os.path.join(run_dir, "config.yml")))
    raw["model_spec"]["device"] = "cuda"
    raw["model_spec"]["pretrained"] = False
    mh = raw["model_spec"].setdefault("extra_config", {}).setdefault("multihead", {})
    mh.update(compile_backbone=bool(compile_encoder), num_sources=0, num_prototypes=0, source_head=False)
    mh.pop("kd", None)
    mh.pop("recon", None)
    mh.pop("cola", None)
    cfg = RunConfig.model_validate(raw)
    teacher = get_model(cfg.model_spec, num_classes=int((mh.get("head_sizes") or {}).get("species", 1)))
    state = torch.load(os.path.join(run_dir, ckpt), map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    state = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in state.items()}
    res = teacher.load_state_dict(state, strict=False)
    if res.missing_keys:
        raise RuntimeError(f"KD teacher {run_dir}/{ckpt}: missing keys {res.missing_keys[:10]}")
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    logger.info(
        "KD teacher loaded from %s/%s: %s, heads %s, %.1fM parameters",
        run_dir, ckpt, type(teacher).__module__, getattr(teacher, "head_sizes", {}),
        sum(p.numel() for p in teacher.parameters()) / 1e6,
    )
    return teacher


_COMPILED_HEAD_FNS = ("prototype_logits", "orthogonality_loss")


def compile_head_fns(core: nn.Module) -> None:
    """Replace the model's prototype head and orthogonality loss by torch.compile'd versions (instance attributes:
    the module tree, state_dict and the class methods are unchanged)."""
    for name in _COMPILED_HEAD_FNS:
        fn = getattr(core, name, None)
        if fn is not None and name not in core.__dict__:
            object.__setattr__(core, name, torch.compile(fn))
    logger.info("multihead.compile_heads: compiled %s", [n for n in _COMPILED_HEAD_FNS if n in core.__dict__])


def sample_mixup(
    batch_size: int,
    n: int,
    alpha: float,
    beta: float,
    omega: float,
    device: torch.device,
    nosync: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample multi-signal mixup components.

    ``nosync`` draws exactly the same random numbers (same generators, same order) but moves the CPU draws to
    the GPU through pinned memory without blocking, and skips the distributions' argument validation, so the
    host does not wait for the GPU.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``idx`` (B, n+1) long: batch index of each component (column 0 is the example itself);
        ``active`` (B, n+1) bool: which components are used;
        ``weights`` (B, n+1) float: mixing weights, already divided by ``sqrt(sum w^2)``.
    """
    k = n + 1
    idx = torch.stack(
        [torch.arange(batch_size, device=device)] + [torch.randperm(batch_size, device=device) for _ in range(n)],
        dim=1,
    )
    def _dev(t: torch.Tensor) -> torch.Tensor:
        if nosync and device.type == "cuda" and t.device.type == "cpu":
            return t.pin_memory().to(device, non_blocking=True)
        return t.to(device)

    if n > 0:
        p = _dev(torch.distributions.Beta(alpha, beta).sample((batch_size,)))
        if nosync:
            # total_count as a device tensor: a Python int would be copied from pageable memory (a stream sync).
            count = torch.full_like(p, float(n))
            n_extra = torch.distributions.Binomial(count, p, validate_args=False).sample().long()
        else:
            n_extra = torch.distributions.Binomial(n, p).sample().long()
    else:
        n_extra = torch.zeros(batch_size, dtype=torch.long, device=device)
    active = torch.arange(k, device=device).unsqueeze(0) <= n_extra.unsqueeze(1)
    gamma = _dev(torch.distributions.Gamma(omega, 1.0).sample((batch_size, k))).clamp_min(1e-6)
    w = gamma * active
    w = w / w.sum(dim=1, keepdim=True)
    w = w / w.pow(2).sum(dim=1, keepdim=True).sqrt()
    return idx, active, w


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``x`` over ``mask`` without a host sync (0, with a zero gradient, when the mask is empty).

    Returns
    -------
    torch.Tensor
        Scalar.
    """
    m = mask.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1.0)


def _sample_valid(comp_valid: torch.Tensor, active: torch.Tensor, rule: str) -> torch.Tensor:
    """Which examples train a head, given per-component label availability.

    Returns
    -------
    torch.Tensor
        Bool (B,).
    """
    if rule == "all":
        return (comp_valid | ~active).all(dim=1) & comp_valid.any(dim=1)
    return comp_valid.any(dim=1)


def index_set_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    comp_valid: torch.Tensor,
    active: torch.Tensor,
    rule: str,
    nosync: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Softmax CE with uniform targets over each example's set of class indices.

    ``nosync`` computes the same masked means without host synchronisation (no ``.any()`` / boolean indexing).

    Parameters
    ----------
    logits : torch.Tensor
        (B, C).
    targets : torch.Tensor
        (B, K) class index per mix component (any value where ``comp_valid`` is False).
    comp_valid : torch.Tensor
        (B, K) bool: component is active and labelled for this head.
    active : torch.Tensor
        (B, K) bool: component is part of the mix.
    rule : str
        ``any`` or ``all`` (see ``DEFAULT_MIX_RULES``).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Mean loss over valid examples (0 with grad if none), valid mask (B,), and top-1
        accuracy over valid examples (prediction in the target set).
    """
    valid = _sample_valid(comp_valid, active, rule)
    if nosync:
        logp = F.log_softmax(logits.float(), dim=1)
        safe = targets.clamp_min(0)
        picked = logp.gather(1, safe) * comp_valid
        per_ex = -picked.sum(dim=1) / comp_valid.sum(dim=1).clamp_min(1)
        with torch.no_grad():
            pred = logits.argmax(dim=1, keepdim=True)
            hit = ((pred == safe) & comp_valid).any(dim=1)
        return _masked_mean(per_ex, valid), valid, _masked_mean(hit.float(), valid)
    if not valid.any():
        return logits.sum() * 0.0, valid, logits.new_zeros(())
    logp = F.log_softmax(logits.float(), dim=1)
    safe = targets.clamp_min(0)
    picked = logp.gather(1, safe) * comp_valid
    per_ex = -picked.sum(dim=1) / comp_valid.sum(dim=1).clamp_min(1)
    loss = per_ex[valid].mean()
    with torch.no_grad():
        pred = logits.argmax(dim=1, keepdim=True)
        hit = ((pred == safe) & comp_valid).any(dim=1)
        acc = hit[valid].float().mean()
    return loss, valid, acc


def index_set_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    comp_valid: torch.Tensor,
    active: torch.Tensor,
    rule: str,
    negative: Optional[torch.Tensor] = None,
    listed: Optional[torch.Tensor] = None,
    listed_mode: str = "none",
    listed_value: float = 0.5,
    soft: Optional[torch.Tensor] = None,
    soft_valid: Optional[torch.Tensor] = None,
    soft_neg_weight: float = 1.0,
    asl_gamma_neg: float = 0.0,
    asl_margin: float = 0.05,
    nosync: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sigmoid BCE against the multi-hot set of each example's class indices.

    ``soft_neg_weight`` < 1 down-weights the classes a pseudolabelled example does not list;
    ``asl_gamma_neg`` > 0 switches on asymmetric focusing of the negatives (margin ``asl_margin``).

    ``soft`` (B, C): teacher probabilities of pseudolabelled soundscape audio in the example;
    the target becomes the element-wise maximum with them. ``soft_valid`` (B,) marks examples
    that contain a soundscape-only component: they are trained even without index labels.

    ``negative`` (B,) marks verified no-call examples: they are trained with an all-zero target.
    ``listed`` (B, C) marks species the recordist listed as audible somewhere in the recording
    (no timestamps). For such a class that is NOT already a positive of the crop:
      ``mask``     - drop it from the loss (neither positive nor negative);
      ``soft``     - use ``listed_value`` (e.g. 0.5) as the target;
      ``positive`` - use 1.0.

    Same arguments and return values as ``index_set_ce``. The loss is summed over classes and
    averaged over valid examples.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Loss, valid mask (B,), top-1 accuracy over valid examples.
    """
    valid = _sample_valid(comp_valid, active, rule)
    labelled = valid
    if negative is not None:
        valid = valid | negative
    if soft_valid is not None:
        valid = valid | soft_valid
    if not nosync and not valid.any():
        return logits.sum() * 0.0, valid, logits.new_zeros(())
    safe = targets.clamp_min(0)
    multihot = torch.zeros_like(logits, dtype=torch.float32).scatter_reduce(
        1, safe, comp_valid.float(), reduce="amax", include_self=True
    )
    target = multihot
    weight = None
    if listed is not None and listed_mode != "none":
        uncertain = (listed > 0) & (multihot == 0)
        if listed_mode == "mask":
            weight = (~uncertain).float()
        else:
            target = torch.where(
                uncertain, torch.full_like(multihot, 1.0 if listed_mode == "positive" else listed_value), multihot
            )
    if soft is not None:
        target = torch.maximum(target, soft.to(target.dtype))
    per_cls = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
    if asl_gamma_neg > 0:
        # Asymmetric loss (Ridnik et al. 2021): easy negatives are down-weighted by p_m ** gamma, with a
        # probability margin; positives are untouched.
        p_m = (torch.sigmoid(logits.float()) - asl_margin).clamp_min(0.0)
        per_cls = torch.where(target > 0, per_cls, per_cls * p_m.detach() ** asl_gamma_neg)
    if soft_valid is not None and soft_neg_weight < 1.0:
        # Pseudolabelled items: classes the teacher did not flag are uncertain, not negative.
        down = soft_valid[:, None] & (target <= 0)
        w_neg = torch.where(down, torch.full_like(per_cls, soft_neg_weight), torch.ones_like(per_cls))
        weight = w_neg if weight is None else weight * w_neg
    per_ex = (per_cls * weight).sum(dim=1) if weight is not None else per_cls.sum(dim=1)
    if nosync:
        with torch.no_grad():
            pred = logits.argmax(dim=1, keepdim=True)
            hit = ((pred == safe) & comp_valid).any(dim=1)
        return _masked_mean(per_ex, valid), labelled, _masked_mean(hit.float(), labelled)
    loss = per_ex[valid].mean()
    with torch.no_grad():
        pred = logits.argmax(dim=1, keepdim=True)
        hit = ((pred == safe) & comp_valid).any(dim=1)
        acc = hit[labelled].float().mean() if labelled.any() else logits.new_zeros(())
    return loss, labelled, acc


def multihot_ce(
    logits: torch.Tensor,
    multihot: torch.Tensor,
    valid: torch.Tensor,
    nosync: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Softmax CE with uniform targets over a multi-hot target.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Mean loss over valid examples (0 with grad if none) and top-1 accuracy.
    """
    valid = valid & (multihot.sum(dim=1) > 0)
    if nosync:
        logp = F.log_softmax(logits.float(), dim=1)
        per_ex = -(logp * multihot).sum(dim=1) / multihot.sum(dim=1).clamp_min(1)
        with torch.no_grad():
            hit = multihot.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1) > 0
        return _masked_mean(per_ex, valid), _masked_mean(hit.float(), valid)
    if not valid.any():
        return logits.sum() * 0.0, logits.new_zeros(())
    logp = F.log_softmax(logits.float(), dim=1)
    per_ex = -(logp * multihot).sum(dim=1) / multihot.sum(dim=1).clamp_min(1)
    loss = per_ex[valid].mean()
    with torch.no_grad():
        hit = multihot.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1) > 0
        acc = hit[valid].float().mean()
    return loss, acc


class MultiHeadStrategy(TrainingStrategy):
    """Strategy for Perch-2.0-style multi-head training."""

    def __init__(
        self,
        criterion: Optional[nn.Module],
        device: torch.device,
        settings: Optional[MultiHeadSettings] = None,
    ) -> None:
        super().__init__(criterion, device)
        self.settings = settings or MultiHeadSettings()
        logger.info("MultiHeadStrategy settings: %s", self.settings)

    def get_expected_metrics_format(self) -> str:
        return "multihead"

    @torch.no_grad()
    def _update_difficulty(self, logits: torch.Tensor, tgt: torch.Tensor, comp_valid: torch.Tensor) -> None:
        """Track how well each species is learned and publish it for adaptive sampling.

        Difficulty of a class = running mean of (1 - predicted probability) over its positive
        examples; classes not seen yet count as fully difficult. Written to AVEX_ADAPT_FILE
        every 25 steps (read by ``AudioDataset._adaptive_indices`` in the loader workers).
        """
        import numpy as np

        multihot = torch.zeros_like(logits, dtype=torch.float32).scatter_reduce(
            1, tgt.clamp_min(0), comp_valid.float(), reduce="amax", include_self=True
        )
        miss = ((1.0 - torch.sigmoid(logits.float())) * multihot).sum(0)
        if not hasattr(self, "_adapt_n"):
            self._adapt_n = torch.zeros_like(miss)
            self._adapt_m = torch.zeros_like(miss)
        self._adapt_n.mul_(0.98).add_(multihot.sum(0))
        self._adapt_m.mul_(0.98).add_(miss)
        if self._train_steps % 25 == 0:
            diff = torch.where(
                self._adapt_n > 0.5, self._adapt_m / self._adapt_n.clamp_min(1e-3), torch.ones_like(miss)
            )
            path = os.environ["AVEX_ADAPT_FILE"]
            np.save(path + ".tmp.npy", diff.clamp(0.0, 1.0).cpu().numpy())
            os.replace(path + ".tmp.npy", path)
            self.additional_difficulty = float(diff.mean())

    @torch.no_grad()
    def _channel_augment(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        """Random low-pass and synthetic reverberation, per example, in the frequency domain.

        Returns
        -------
        torch.Tensor
            Waveforms of the same shape and (for reverberation) the same RMS level.
        """
        s = self.settings
        b, n = wav.shape
        spec = torch.fft.rfft(wav.float(), dim=1)
        freqs = torch.fft.rfftfreq(n, d=1.0 / sr).to(wav.device)
        if s.lowpass_prob > 0:
            lo, hi = float(s.lowpass_hz[0]), float(s.lowpass_hz[1])
            cut = torch.exp(torch.empty(b, 1, device=wav.device).uniform_(math.log(lo), math.log(hi)))
            apply = torch.rand(b, 1, device=wav.device) < s.lowpass_prob
            # 4th-order Butterworth magnitude response
            gain = 1.0 / torch.sqrt(1.0 + (freqs[None, :] / cut) ** 8)
            spec = spec * torch.where(apply, gain, torch.ones_like(gain))
        if s.reverb_prob > 0:
            rt = torch.empty(b, 1, device=wav.device).uniform_(float(s.reverb_rt60[0]), float(s.reverb_rt60[1]))
            m = int(1.5 * sr)
            t = torch.arange(m, device=wav.device)[None, :] / sr
            tail = torch.randn(b, m, device=wav.device) * torch.exp(-6.9078 * t / rt)  # -60 dB at t = RT60
            tail[:, 0] = 0.0
            wet = 10.0 ** (torch.empty(b, 1, device=wav.device).uniform_(-12.0, 0.0) / 20.0)
            ir = torch.zeros(b, n, device=wav.device)
            ir[:, 0] = 1.0
            ir[:, :m] = ir[:, :m] + wet * tail / tail.norm(dim=1, keepdim=True).clamp_min(1e-6)
            apply = torch.rand(b, 1, device=wav.device) < s.reverb_prob
            h = torch.fft.rfft(ir, dim=1)
            spec = spec * torch.where(apply, h, torch.ones_like(h))
        out = torch.fft.irfft(spec, n=n, dim=1)
        rms_in = wav.float().pow(2).mean(1, keepdim=True).sqrt()
        rms_out = out.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
        return (out * (rms_in / rms_out).clamp(max=10.0)).to(wav.dtype)

    def _teacher_forward(self, core: nn.Module, wav: torch.Tensor, run: bool = True) -> Dict[str, torch.Tensor] | None:
        """Update the EMA teacher from the student and run it on the unmixed clips.

        Returns
        -------
        dict[str, torch.Tensor]
            The teacher's outputs (``embedding``, ``species``, ...), detached.
        """
        import copy

        teacher = getattr(self, "_teacher", None)
        if teacher is None:
            # The compiled backbone callable lives outside the module tree and cannot be copied.
            compiled = core.__dict__.pop("_compiled_features", None)
            heads = {k: core.__dict__.pop(k) for k in _COMPILED_HEAD_FNS if k in core.__dict__}
            try:
                teacher = copy.deepcopy(core)
            finally:
                if compiled is not None:
                    core.__dict__["_compiled_features"] = compiled
                core.__dict__.update(heads)
            teacher.__dict__["_compiled_features"] = None
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self._teacher = teacher
        else:
            m = self.settings.mt_ema
            for pt, ps in zip(teacher.parameters(), core.parameters(), strict=True):
                pt.lerp_(ps.detach(), 1.0 - m)
            for bt, bs in zip(teacher.buffers(), core.buffers(), strict=True):
                bt.copy_(bs)
        return teacher(wav) if run else None

    def forward(self, model: nn.Module, batch: Dict[str, Any]) -> TrainingResult:  # noqa: C901
        """Mix, run every head and combine the masked losses.

        Returns
        -------
        TrainingResult
            Total loss, species top-1 (scaled by batch size) and per-head metrics.
        """
        s = self.settings
        w = s.loss_weights
        wav = batch["raw_wav"]
        bsz = wav.size(0)
        device = wav.device
        core = model.module if hasattr(model, "module") else model
        if getattr(s, "compile_heads", False) and not getattr(self, "_heads_compiled", False):
            compile_head_fns(core)
            self._heads_compiled = True

        # ---------------- mixup ---------------- #
        n_mix = s.mixup_n if model.training else 0
        if model.training:
            self._train_steps = getattr(self, "_train_steps", 0) + 1
            if s.mixup_off_after_step is not None and self._train_steps > s.mixup_off_after_step:
                n_mix = 0
        idx, active, mix_w = sample_mixup(
            bsz, n_mix, s.mixup_alpha, s.mixup_beta, s.mixup_omega, device, nosync=bool(getattr(s, "sync_free", False))
        )
        if model.training and s.gain_prob > 0:
            g_db = torch.empty(bsz, 1, device=device).uniform_(float(s.gain_db[0]), float(s.gain_db[1]))
            apply = torch.rand(bsz, 1, device=device) < s.gain_prob
            wav = wav * torch.where(apply, 10.0 ** (g_db / 20.0), torch.ones_like(g_db))
        if model.training and (getattr(s, "lowpass_prob", 0) > 0 or getattr(s, "reverb_prob", 0) > 0):
            wav = self._channel_augment(wav, int(getattr(core, "sample_rate", 0) or 32000))
        clean_wav = wav
        mt_on = model.training and (w.get("mt_logit", 0) != 0 or w.get("mt_embed", 0) != 0)
        t_out = self._teacher_forward(core, wav) if mt_on else None
        if model.training and not mt_on and getattr(s, "mt_track", False):
            with torch.no_grad():
                self._teacher_forward(core, wav, run=False)
        if n_mix > 0:
            with rf("ph:mixup"):
                mixed = torch.zeros_like(wav)
                for k in range(idx.size(1)):
                    mixed = mixed + mix_w[:, k : k + 1] * wav[idx[:, k]]
                wav = mixed

        recon_mode = getattr(s, "recon_mode", "off") if model.training and hasattr(core, "recon_decoder") else "off"
        recon_kw = {}
        if recon_mode in ("same", "none") and getattr(s, "recon_target", "mix") == "clean":
            recon_kw["recon_target_wav"] = clean_wav
        if model.training and w.get("kd_frame", 0) != 0:
            core.emit_species_frames = True  # per-frame lme species logits for frame-level distillation
        with rf("ph:model_forward"):
            out = model(wav, padding_mask=batch.get("padding_mask"), **recon_kw)

        total = wav.new_zeros(())
        # multihead.sync_free: metrics stay on the GPU as tensors (read once per log interval by the metrics
        # tracker) and the losses use sync-free masked means, so the host never waits for the GPU mid-step.
        nosync = bool(getattr(s, "sync_free", False))

        def _m(x: torch.Tensor) -> Any:  # noqa: ANN401
            return x.detach() if nosync else float(x)

        metrics: Dict[str, float] = {"mix_n": _m(active.sum(dim=1).float().mean())}

        def add(name: str, loss: torch.Tensor, weight_key: Optional[str] = None) -> None:
            nonlocal total
            weight = w[weight_key or name]
            if weight != 0:
                total = total + weight * loss
            metrics[f"loss_{name}"] = _m(loss.detach())

        species_acc = 0.0
        species_valid = torch.zeros(bsz, dtype=torch.bool, device=device)

        # ---------------- single-index heads ---------------- #
        for head, key in (
            ("species", "mh_species"),
            ("lifestage", "mh_lifestage"),
            ("source", "mh_source"),
            ("fine", "mh_fine"),
        ):
            if head not in out or key not in batch:
                continue
            head_active = active
            if head == "species" and "mh_species_set" in batch:
                # Pseudolabelled crops carry a SET of species per example (the species detected
                # inside the crop); flatten (component, set-slot) into one target axis.
                sets = batch["mh_species_set"][idx]  # (B, K, S)
                tgt = sets.flatten(1)
                head_active = active.repeat_interleave(sets.size(2), dim=1)
            elif head == "fine" and "mh_fine_set" in batch:
                # time-local fine targets: the fine classes of the labelled events inside the crop
                sets = batch["mh_fine_set"][idx]  # (B, K, S)
                tgt = sets.flatten(1)
                head_active = active.repeat_interleave(sets.size(2), dim=1)
            else:
                tgt = batch[key][idx]
            comp_valid = head_active & (tgt >= 0)
            use_bce = head == "species" and s.species_loss == "bce"
            set_loss = index_set_bce if use_bce else index_set_ce
            neg_kw = {}
            if use_bce and "mh_nocall" in batch:
                # every active component is a no-call clip -> an all-negative example
                neg_kw = {"negative": (batch["mh_nocall"][idx] | ~active).all(dim=1)}
            if use_bce and s.bg_listed_mode != "none" and "mh_bg_listed" in batch:
                # union of the recordist lists of every active component of the mix
                listed = (batch["mh_bg_listed"][idx] * active.unsqueeze(-1)).amax(dim=1)
                neg_kw = {
                    **neg_kw,
                    "listed": listed,
                    "listed_mode": s.bg_listed_mode,
                    "listed_value": s.bg_listed_value,
                }
            if use_bce and "mh_soft" in batch:
                act = active.unsqueeze(-1)
                neg_kw = {
                    **neg_kw,
                    "soft": (batch["mh_soft"][idx] * act).amax(dim=1),
                    "soft_valid": (batch["mh_soft_only"][idx] & active).any(dim=1),
                }
                if getattr(s, "ss_neg_weight", 1.0) < 1.0:
                    neg_kw["soft_neg_weight"] = float(s.ss_neg_weight)
            if use_bce and getattr(s, "asl_gamma_neg", 0.0) > 0:
                neg_kw = {**neg_kw, "asl_gamma_neg": float(s.asl_gamma_neg), "asl_margin": float(s.asl_margin)}
            with rf(f"ph:loss_{head}"):
                if nosync:
                    neg_kw["nosync"] = True
                loss, valid, acc = set_loss(out[head], tgt, comp_valid, head_active, s.mix_rules[head], **neg_kw)
            add(head, loss)
            if head == "species":
                sp_loss, sp_tgt, sp_valid, sp_soft = loss.detach(), tgt, comp_valid, neg_kw.get("soft")
            metrics[f"acc_{head}"] = _m(acc)
            metrics[f"frac_{head}"] = _m(valid.float().mean())
            if head == "species" and model.training and os.environ.get("AVEX_ADAPT_FILE"):
                self._update_difficulty(out[head], tgt, comp_valid)
            if head == "species":
                species_acc = _m(acc)
                species_valid = valid
                if "proto" in out:
                    with rf("ph:loss_proto"):
                        p_loss, _, p_acc = set_loss(
                            out["proto"], tgt, comp_valid, head_active, s.mix_rules["proto"], **neg_kw
                        )
                    add("proto", p_loss)
                    metrics["acc_proto"] = _m(p_acc)
                if "species_pooled" in out and w.get("species_pooled", 0) != 0:
                    # same targets, through the mean-pooled embedding
                    if getattr(s, "pooled_species_loss", "softmax") == "bce" and use_bce:
                        pl_loss, _, pl_acc = index_set_bce(
                            out["species_pooled"], tgt, comp_valid, head_active, s.mix_rules["species"], **neg_kw
                        )
                    else:
                        pl_loss, _, pl_acc = index_set_ce(
                            out["species_pooled"], tgt, comp_valid, head_active, s.mix_rules["species"], nosync=nosync
                        )
                    add("species_pooled", pl_loss)
                    metrics["acc_species_pooled"] = _m(pl_acc)

        # ---------------- multi-hot heads ---------------- #
        for head, key in (("audioset", "mh_audioset"), ("calltype", "mh_calltype")):
            if head not in out or key not in batch:
                continue
            comp_mh = batch[key][idx] * active.unsqueeze(-1)  # (B, K, C)
            comp_valid = active & (batch[key].sum(dim=1) > 0)[idx]
            valid = _sample_valid(comp_valid, active, s.mix_rules[head])
            loss, acc = multihot_ce(out[head], comp_mh.amax(dim=1), valid, nosync=nosync)
            add(head, loss)
            metrics[f"acc_{head}"] = _m(acc)
            metrics[f"frac_{head}"] = _m(valid.float().mean())

        # ---------------- prototype orthogonality ---------------- #
        if "proto" in out and w["ortho"] != 0:
            add("ortho", core.orthogonality_loss())

        # ---------------- self-distillation (phase 2) ---------------- #
        if w["distill"] != 0 and "proto" in out and "species" in out and species_valid.any():
            teacher = F.softmax(out["proto"].detach().float(), dim=1)
            student = getattr(s, "distill_target", "species")
            logp = F.log_softmax(out[student if student in out else "species"].float(), dim=1)
            add("distill", -(teacher * logp).sum(dim=1)[species_valid].mean())

        # ---------------- KoLeo ---------------- #
        if model.training and w.get("koleo", 0) != 0 and bsz > 1:
            z = F.normalize(out["embedding"].float(), dim=1)
            dist = torch.cdist(z, z) + torch.eye(bsz, device=device) * 10.0
            add("koleo", -torch.log(dist.min(dim=1).values + 1e-8).mean())

        # ---------------- same-recording contrastive (COLA-style) ---------------- #
        if model.training and w.get("cola", 0) != 0 and clean_wav.size(-1) >= 2 * 5 * 32000 - 8 and bsz > 2:
            half = clean_wav.size(-1) // 2
            views = torch.cat([clean_wav[:, :half], clean_wav[:, half : 2 * half]], dim=0)
            z = core(views)["embedding"].float()
            if hasattr(core, "contrast_proj"):
                z = core.contrast_proj(z)
            z = F.normalize(z, dim=1)
            sim = z[:bsz] @ z[bsz:].T / float(getattr(s, "cola_temp", 0.1))
            tgt_i = torch.arange(bsz, device=device)
            cola = 0.5 * (F.cross_entropy(sim, tgt_i) + F.cross_entropy(sim.T, tgt_i))
            add("cola", cola)
            metrics["acc_cola"] = float((sim.argmax(1) == tgt_i).float().mean())

        # ---------------- masked log-mel reconstruction ---------------- #
        if recon_mode != "off":
            rc = out
            if recon_mode == "separate":
                tgt_wav = clean_wav if getattr(s, "recon_target", "mix") == "clean" else None
                rc = core.recon_forward(wav, tgt_wav)
            if "recon_pred" in rc:
                err = (rc["recon_pred"].float() - rc["recon_target"].float()) ** 2
                m = rc["recon_mask"].float()
                add("recon", (err * m).sum() / m.sum().clamp_min(1.0))
                metrics["recon_frac"] = float(m.mean())

        # ---------------- mean teacher ---------------- #
        if t_out is not None:
            start = getattr(s, "mt_start_step", 0)
            ramp = min(1.0, max(0.0, (self._train_steps - start) / max(1, s.mt_ramp_steps)))
            act = active.unsqueeze(-1)
            if w.get("mt_logit", 0) != 0 and "species" in out:
                t_logit = t_out["species"].float()[idx]  # (B, K, C)
                if s.species_loss == "bce":
                    target = (torch.sigmoid(t_logit) * act).amax(dim=1)
                    labelled = None
                    if (getattr(s, "mt_label_floor", False) or getattr(s, "mt_topk", 0)) and "sp_tgt" in locals():
                        labelled = torch.zeros_like(target).scatter_reduce(
                            1, sp_tgt.clamp_min(0), sp_valid.float(), reduce="amax", include_self=True
                        )
                        if sp_soft is not None:
                            labelled = torch.maximum(labelled, sp_soft.to(labelled.dtype))
                    if getattr(s, "mt_label_floor", False) and labelled is not None:
                        target = torch.maximum(target, labelled)
                    per_cls = F.binary_cross_entropy_with_logits(out["species"].float(), target, reduction="none")
                    k = getattr(s, "mt_topk", 0)
                    if k and k < target.size(1):
                        keep = torch.zeros_like(target).scatter_(1, target.topk(k, dim=1).indices, 1.0)
                        if labelled is not None:
                            keep = torch.maximum(keep, (labelled > 0).float())
                        per_cls = per_cls * keep
                    mt = per_cls.sum(1)
                else:
                    wk = (mix_w * active).unsqueeze(-1)
                    target = (F.softmax(t_logit, dim=-1) * wk).sum(1) / wk.sum(1).clamp_min(1e-6)
                    mt = -(target * F.log_softmax(out["species"].float(), dim=1)).sum(1)
                scale = 1.0
                cap = getattr(s, "mt_cap_ratio", 0.0)
                if cap > 0 and "sp_loss" in locals():
                    scale = float(torch.clamp(cap * sp_loss / mt.mean().detach().clamp_min(1e-6), max=1.0))
                total = total + ramp * scale * w["mt_logit"] * mt.mean()
                metrics["loss_mt_logit"] = float(mt.mean().detach())
            if w.get("mt_embed", 0) != 0:
                t_emb = (t_out["embedding"].float()[idx] * (mix_w * active).unsqueeze(-1)).sum(1)
                mt = 1.0 - F.cosine_similarity(out["embedding"].float(), t_emb, dim=1)
                total = total + ramp * w["mt_embed"] * mt.mean()
                metrics["loss_mt_embed"] = float(mt.mean().detach())

        # ---------------- teacher -> student distillation ---------------- #
        kd_w_logit, kd_w_embed, kd_w_frame = w.get("kd_logit", 0), w.get("kd_embed", 0), w.get("kd_frame", 0)
        if model.training and (kd_w_logit != 0 or kd_w_embed != 0 or kd_w_frame != 0):
            kd_teacher = getattr(self, "_kd_model", None)
            if kd_teacher is None:
                kd_teacher = load_kd_teacher(s.kd_run, s.kd_ckpt, device, getattr(s, "kd_compile", True))
                self._kd_model = kd_teacher
                if kd_w_frame != 0:
                    kd_teacher.emit_species_frames = True
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                kd_out = kd_teacher(wav)
            if kd_w_logit != 0 and "species" in out and "species" in kd_out:
                temp = float(getattr(s, "kd_temp", 1.0))
                t_lg = kd_out["species"].float() / temp
                s_lg = out["species"].float() / temp
                if t_lg.size(1) != s_lg.size(1):
                    raise RuntimeError(f"KD teacher has {t_lg.size(1)} species, student {s_lg.size(1)}")
                if s.species_loss == "bce":
                    kd_l = F.binary_cross_entropy_with_logits(s_lg, torch.sigmoid(t_lg), reduction="none").sum(1)
                else:
                    kd_l = (temp**2) * F.kl_div(
                        F.log_softmax(s_lg, dim=1), F.log_softmax(t_lg, dim=1), log_target=True, reduction="none"
                    ).sum(1)
                total = total + kd_w_logit * kd_l.mean()
                metrics["loss_kd_logit"] = float(kd_l.mean().detach())
                with torch.no_grad():
                    metrics["kd_top1_agree"] = float((s_lg.argmax(1) == t_lg.argmax(1)).float().mean())
            if kd_w_frame != 0 and "species_frames" in out and "species_frames" in kd_out:
                temp = float(getattr(s, "kd_temp", 1.0))
                sf = out["species_frames"].float() / temp  # (B, Ts, C)
                tf = kd_out["species_frames"].float() / temp  # (B, Tt, C)
                if tf.size(1) != sf.size(1):
                    tf = F.adaptive_avg_pool1d(tf.transpose(1, 2), sf.size(1)).transpose(1, 2)
                kd_f = F.binary_cross_entropy_with_logits(sf, torch.sigmoid(tf), reduction="none").sum(2).mean()
                total = total + kd_w_frame * kd_f
                metrics["loss_kd_frame"] = float(kd_f.detach())
            if kd_w_embed != 0 and "embedding" in kd_out:
                t_emb = kd_out["embedding"].float()
                s_emb = out["embedding"].float()
                if getattr(s, "kd_embed_mode", "rel") == "cos":
                    kd_e = 1.0 - F.cosine_similarity(core.kd_proj(s_emb), t_emb, dim=1)
                    kd_e = kd_e.mean()
                elif bsz > 2:
                    tau = float(getattr(s, "kd_embed_temp", 0.1))
                    zt = F.normalize(t_emb - t_emb.mean(0, keepdim=True), dim=1)
                    zs = F.normalize(s_emb - s_emb.mean(0, keepdim=True), dim=1)
                    eye = torch.eye(bsz, device=device, dtype=torch.bool)
                    st = (zt @ zt.T / tau).masked_fill(eye, -1e4)
                    ss_ = (zs @ zs.T / tau).masked_fill(eye, -1e4)
                    kd_e = F.kl_div(
                        F.log_softmax(ss_, dim=1), F.log_softmax(st, dim=1), log_target=True, reduction="batchmean"
                    )
                else:
                    kd_e = s_emb.sum() * 0.0
                total = total + kd_w_embed * kd_e
                metrics["loss_kd_embed"] = float(kd_e.detach())

        # XenoMAE auxiliary MAE reconstruction (multihead.xenomae.mae_aux): the model returns the already
        # weighted loss in training; absent otherwise.
        if model.training and "mae_loss" in out:
            total = total + out["mae_loss"]
            metrics["loss_mae"] = _m(out["mae_loss_raw"].detach())

        if not nosync and not torch.isfinite(total):
            logger.warning("Non-finite multi-head loss: %s", metrics)

        self.additional_metrics = metrics
        return TrainingResult(
            loss=total,
            metrics_data=species_acc * bsz,
            batch_size=bsz,
            additional_metrics=metrics,
        )
