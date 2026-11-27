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
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    # Mean teacher (off by default): consistency with an EMA copy of the model, see MultiHeadSettings.
    "mt_logit": 0.0,
    # KoLeo regulariser (DINOv2: 0.1): spreads the L2-normalised embeddings within the batch,
    # -mean(log(distance to the nearest other embedding)).
    "koleo": 0.0,
    # Fine-grained (species x call type) head, only present with data option fine_labels.
    "fine": 0.5,
    "mt_embed": 0.0,
    "audioset": 1.0,
    "calltype": 0.5,
    "lifestage": 0.5,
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
    # Random gain before mixing: with probability gain_prob scale an example by U(gain_db) dB.
    gain_prob: float = 0.0
    gain_db: Tuple[float, float] = (-18.0, 6.0)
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
        gain = cfg.get("gain") or {}
        out.gain_prob = float(gain.get("prob", out.gain_prob))
        out.gain_db = tuple(gain.get("db", out.gain_db))
        mix = cfg.get("mixup") or {}
        out.mixup_n = int(mix.get("n", out.mixup_n))
        out.mixup_alpha = float(mix.get("alpha", out.mixup_alpha))
        out.mixup_beta = float(mix.get("beta", out.mixup_beta))
        out.mixup_omega = float(mix.get("omega", out.mixup_omega))
        mt = cfg.get("mean_teacher") or {}
        out.mt_ema = float(mt.get("ema", out.mt_ema))
        out.mt_ramp_steps = int(mt.get("ramp_steps", out.mt_ramp_steps))
        out.mt_track = bool(mt.get("track", out.mt_track))
        return out


def sample_mixup(
    batch_size: int,
    n: int,
    alpha: float,
    beta: float,
    omega: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample multi-signal mixup components.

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
    if n > 0:
        p = torch.distributions.Beta(alpha, beta).sample((batch_size,)).to(device)
        n_extra = torch.distributions.Binomial(n, p).sample().long()
    else:
        n_extra = torch.zeros(batch_size, dtype=torch.long, device=device)
    active = torch.arange(k, device=device).unsqueeze(0) <= n_extra.unsqueeze(1)
    gamma = torch.distributions.Gamma(omega, 1.0).sample((batch_size, k)).to(device).clamp_min(1e-6)
    w = gamma * active
    w = w / w.sum(dim=1, keepdim=True)
    w = w / w.pow(2).sum(dim=1, keepdim=True).sqrt()
    return idx, active, w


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Softmax CE with uniform targets over each example's set of class indices.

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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sigmoid BCE against the multi-hot set of each example's class indices.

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
    if not valid.any():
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
    per_ex = (per_cls * weight).sum(dim=1) if weight is not None else per_cls.sum(dim=1)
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Softmax CE with uniform targets over a multi-hot target.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Mean loss over valid examples (0 with grad if none) and top-1 accuracy.
    """
    valid = valid & (multihot.sum(dim=1) > 0)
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
            try:
                teacher = copy.deepcopy(core)
            finally:
                if compiled is not None:
                    core.__dict__["_compiled_features"] = compiled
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

        # ---------------- mixup ---------------- #
        n_mix = s.mixup_n if model.training else 0
        if model.training:
            self._train_steps = getattr(self, "_train_steps", 0) + 1
            if s.mixup_off_after_step is not None and self._train_steps > s.mixup_off_after_step:
                n_mix = 0
        idx, active, mix_w = sample_mixup(bsz, n_mix, s.mixup_alpha, s.mixup_beta, s.mixup_omega, device)
        if model.training and s.gain_prob > 0:
            g_db = torch.empty(bsz, 1, device=device).uniform_(float(s.gain_db[0]), float(s.gain_db[1]))
            apply = torch.rand(bsz, 1, device=device) < s.gain_prob
            wav = wav * torch.where(apply, 10.0 ** (g_db / 20.0), torch.ones_like(g_db))
        mt_on = model.training and (w.get("mt_logit", 0) != 0 or w.get("mt_embed", 0) != 0)
        t_out = self._teacher_forward(core, wav) if mt_on else None
        if model.training and not mt_on and getattr(s, "mt_track", False):
            with torch.no_grad():
                self._teacher_forward(core, wav, run=False)
        if n_mix > 0:
            mixed = torch.zeros_like(wav)
            for k in range(idx.size(1)):
                mixed = mixed + mix_w[:, k : k + 1] * wav[idx[:, k]]
            wav = mixed

        out = model(wav, padding_mask=batch.get("padding_mask"))

        total = wav.new_zeros(())
        metrics: Dict[str, float] = {"mix_n": active.sum(dim=1).float().mean().item()}

        def add(name: str, loss: torch.Tensor, weight_key: Optional[str] = None) -> None:
            nonlocal total
            weight = w[weight_key or name]
            if weight != 0:
                total = total + weight * loss
            metrics[f"loss_{name}"] = float(loss.detach())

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
            loss, valid, acc = set_loss(out[head], tgt, comp_valid, head_active, s.mix_rules[head], **neg_kw)
            add(head, loss)
            metrics[f"acc_{head}"] = float(acc)
            metrics[f"frac_{head}"] = valid.float().mean().item()
            if head == "species" and model.training and os.environ.get("AVEX_ADAPT_FILE"):
                self._update_difficulty(out[head], tgt, comp_valid)
            if head == "species":
                species_acc = float(acc)
                species_valid = valid
                if "proto" in out:
                    p_loss, _, p_acc = set_loss(
                        out["proto"], tgt, comp_valid, head_active, s.mix_rules["proto"], **neg_kw
                    )
                    add("proto", p_loss)
                    metrics["acc_proto"] = float(p_acc)

        # ---------------- multi-hot heads ---------------- #
        for head, key in (("audioset", "mh_audioset"), ("calltype", "mh_calltype")):
            if head not in out or key not in batch:
                continue
            comp_mh = batch[key][idx] * active.unsqueeze(-1)  # (B, K, C)
            comp_valid = active & (batch[key].sum(dim=1) > 0)[idx]
            valid = _sample_valid(comp_valid, active, s.mix_rules[head])
            loss, acc = multihot_ce(out[head], comp_mh.amax(dim=1), valid)
            add(head, loss)
            metrics[f"acc_{head}"] = float(acc)
            metrics[f"frac_{head}"] = valid.float().mean().item()

        # ---------------- prototype orthogonality ---------------- #
        if "proto" in out and w["ortho"] != 0:
            add("ortho", core.orthogonality_loss())

        # ---------------- self-distillation (phase 2) ---------------- #
        if w["distill"] != 0 and "proto" in out and "species" in out and species_valid.any():
            teacher = F.softmax(out["proto"].detach().float(), dim=1)
            logp = F.log_softmax(out["species"].float(), dim=1)
            add("distill", -(teacher * logp).sum(dim=1)[species_valid].mean())

        # ---------------- KoLeo ---------------- #
        if model.training and w.get("koleo", 0) != 0 and bsz > 1:
            z = F.normalize(out["embedding"].float(), dim=1)
            dist = torch.cdist(z, z) + torch.eye(bsz, device=device) * 10.0
            add("koleo", -torch.log(dist.min(dim=1).values + 1e-8).mean())

        # ---------------- mean teacher ---------------- #
        if t_out is not None:
            ramp = min(1.0, self._train_steps / max(1, s.mt_ramp_steps))
            act = active.unsqueeze(-1)
            if w.get("mt_logit", 0) != 0 and "species" in out:
                t_logit = t_out["species"].float()[idx]  # (B, K, C)
                if s.species_loss == "bce":
                    target = (torch.sigmoid(t_logit) * act).amax(dim=1)
                    mt = F.binary_cross_entropy_with_logits(out["species"].float(), target, reduction="none").sum(1)
                else:
                    wk = (mix_w * active).unsqueeze(-1)
                    target = (F.softmax(t_logit, dim=-1) * wk).sum(1) / wk.sum(1).clamp_min(1e-6)
                    mt = -(target * F.log_softmax(out["species"].float(), dim=1)).sum(1)
                total = total + ramp * w["mt_logit"] * mt.mean()
                metrics["loss_mt_logit"] = float(mt.mean().detach())
            if w.get("mt_embed", 0) != 0:
                t_emb = (t_out["embedding"].float()[idx] * (mix_w * active).unsqueeze(-1)).sum(1)
                mt = 1.0 - F.cosine_similarity(out["embedding"].float(), t_emb, dim=1)
                total = total + ramp * w["mt_embed"] * mt.mean()
                metrics["loss_mt_embed"] = float(mt.mean().detach())

        if not torch.isfinite(total):
            logger.warning("Non-finite multi-head loss: %s", metrics)

        self.additional_metrics = metrics
        return TrainingResult(
            loss=total,
            metrics_data=species_acc * bsz,
            batch_size=bsz,
            additional_metrics=metrics,
        )
