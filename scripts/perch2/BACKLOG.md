# Perch-2.0-style multi-head work: long-term experiment backlog

Living document. Re-prioritise as results arrive; the run-by-run log is `runs/perch2/fast/BACKLOG.md`,
external research answers are in `runs/perch2/fast/research/`.

## Fast-mode benchmark (the default test bed)

- 48 POW bird species, <=500 training recordings per species (23,372), 30 passes (~2.7k steps), ~17 min on one H100.
- Reference: BCE species loss + BirdCODE pseudolabels (crop-level labels incl. background species).
- Scores per run: held-out focal val (cmAP/top-1), BirdSet POW soundscapes (cmAP/AUROC/top-1), embeddings of
  100 unseen bird species (retrieval ROC-AUC / P@1 / NMI), Giant Otters call types (retrieval ROC-AUC).
- Noise floor (3 seeds): score range 0.019, POW cmAP range 0.028, val cmAP range 0.011. Confirm any win with a second seed.
- POW is BirdSet's validation soundscape set: fine for development, final claims go to the other BirdSet test sets.

## What is established so far (single seeds unless stated)

| Finding | Size | Status |
|---|---|---|
| Background-species pseudolabels are where the POW gain comes from | -0.10 POW cmAP without them (= weak labels) | large, far outside noise |
| Stricter detector threshold (0.6 vs 0.4) hurts POW | -0.08 | large |
| BCE beats softmax with pseudolabels | +0.13 POW cmAP at 60 passes | large, not re-run at 30 passes |
| Weak labels give slightly better held-out focal cmAP | +0.02 | small, 1 run |
| 5 s-only crops | +0.010 val cmAP over best seed, POW within noise | candidate, seed 2 pending |
| Dropout 0.2, no source loss, crops always on a detection, noise p=0.5 (SNR -5..20) | within noise | no effect detectable |

## Priority 1 - in flight or next (cheap, knobs exist)

1. First round remainder: lr 3e-4 / 1e-3, mixup 0 / 3, no aux heads, AudioSet background, noise p 0.4 / 0.8.
2. Research-backed: noise at SNR 3-30 dB (reference for the noise study), 7.5% no-call examples, gain, SpecAugment.
3. Noise scale and diversity: 100 / 1,000 / 10,000 / all files; single families (soundscape, AudioSet, WHAM,
   ships, urban) at 1,000 files each.
4. Back-fill held-out-species and Giant Otters scores for every finished run; get their seed spread.

## Priority 2 - pseudolabelling (highest expected yield; user priority)

P2.1 Lower detector thresholds and soft targets. The BirdCODE release has unthresholded frame scores: convert
     them (Slurm job), then test thresholds 0.2 / 0.3 and score-valued targets. Needs: conversion job, a
     `pseudolabel_soft` option. Prediction: more recall of secondary species helps POW further.
P2.2 More background species per crop (cap 4 -> 8). Knob exists.
P2.3 Xeno-canto background species (`Associated Taxa`): recording-level, no timestamps. Audit format and
     coverage first (metadata job). Strategies to compare:
       a. union: add them as crop labels (weight 1.0 and 0.5);
       b. gate: keep a low-score detection only if its species is in the recordist's background list;
       c. prior: lower the detector threshold for listed species only (needs P2.1).
P2.4 Ensemble of our own fast-mode models as a pseudolabeller (later stage): sliding-window inference of all
     trained runs over the training recordings, averaged, as soft labels for a second training round; compare
     with and combined with BirdCODE. Needs: inference job + event/score table writer.
P2.5 Synthetic scenes: cut confident detections (short snippets with fades) out of focal recordings and place
     several, of different species, at random offsets on noise-pool beds at random SNRs -> strong, timed,
     multi-species labels. Compare with whole-crop mixup at equal compute; try a real/synthetic mixing ratio.
     Needs: snippet extraction via the range reader, a scene composer (collater or GPU).

## Priority 2b - metadata heads (MetaPerch, arXiv 2607.14072; Google DeepMind, Jul 2026)

Paper: auxiliary heads predicting recording metadata on a Perch-2.0-style B3 (no source prediction, no
self-distillation), softmax CE on every head, constant tuned weights, 500k steps. Reported gains over its own
baseline are modest (BirdSet ROC-AUC 0.891 -> 0.906, BEANS accuracy 0.854 -> 0.870; 5 seeds, std 0.001-0.017).
Weights are not released yet (README placeholder). Single-metadata gains: background species +0.019 ROC-AUC
(largest), day-part +0.008 (smallest); S2 level-7 cells were the best location target; gains persist with
metadata on as little as 1% of recordings; constant weights beat gradient surgery / dynamic equalisation;
"mix if any present" beat "mix iff all" and no mixup.

M1 Background-species head: SEPARATE multi-hot head (1 hidden layer, width 512, weight ~1.0) on the recordist's
   background list (`background_species_gbif`, 43% of POW-species xeno-canto recordings); absence = missing, not
   negative. Complements P2.3 (which changes the species targets themselves): compare head-only, targets-only, both.
M2 Location head: S2 level-7 cell classification from latitudeDecimal / longitudeDecimal (weight ~1.0).
M3 Season head: 4 classes, hemisphere-aware, from month + latitude (weight ~0.95).
Needs: generic auxiliary-head support in the multihead_targets transform / collater / strategy (the call-type and
life-stage heads are the existing pattern), an S2 cell function (pure Python), per-head missing masks.
Caveats for fast mode: 48 mostly North-American species carry little geographic signal; 3k steps vs their 500k;
their gains are within ~2x seed std, so every arm needs >= 2 seeds. Their own finding that the median Vizier trial
beat the best on WABAD is a reminder that validation-selected wins may not hold on a second test set (our reason
for adding Dartmouth and score3).

## Priority 3 - scaling laws and what transfers across scale

P3.1 Go SMALLER first and test predictability: micro (12 species x 125) and mini (24 x 250) versions of the
     benchmark. Re-run the settled contrasts there (pseudo vs weak, with/without background species, threshold
     0.4 vs 0.6, BCE vs softmax, 5 s vs 5/10 s). If the small settings rank them the way 48 x 500 does, small
     runs are predictive and can screen ideas; write down predictions for 48 x 500 BEFORE looking.
P3.2 Number of species at fixed examples/species: 12 / 24 / 48 / 96 / 192 / 384 (POW species + nearest
     relatives or most frequent other birds). Scores: known-species val, POW (always over the POW classes
     the model has), unseen-species embeddings, otters. Hold optimiser steps per example constant and also
     report an equal-steps variant (compute confound).
P3.3 Examples per species at fixed species: 50 / 125 / 250 / 500 / 1,000 / 2,000, equal-steps and equal-passes.
P3.4 Fit simple power laws (score vs species, vs examples) and predict the next size up before running it;
     then predict which fast-mode findings should hold for the full 15k-species run and check against it.
     Needs: allowlist builder for arbitrary species sets, `--steps` convenience in the tool, POW-subset scoring.

## Priority 4 - data mix, balance and full-run dynamics at small scale

P4.1 Long-tail simulation: per-species counts drawn from a Zipf-like profile (e.g. 500 down to 10) instead of
     the flat cap; report head vs tail species separately (val, POW). Then test balancing (sqrt / inverse
     frequency sampling, per-class loss weights) against it.
P4.2 Source mix: xeno-canto vs iNaturalist shares (quality vs quantity), with and without the smaller sources.
P4.3 Distractor classes: add many extra species with few examples each (the full run's regime) and watch the
     POW species; add AudioSet as its own head as in the full run.
P4.4 Schedule realism: same number of passes as the full run (45) vs 30; phase-2 self-distillation on top of
     the best phase-1 fast run.

## Priority 5 - model / optimisation (lower expected yield at this scale)

EMA / checkpoint averaging; AdamW + weight decay; no mixup in the last 10-20% of steps; PCEN front-end;
asymmetric loss; backbone size (B0 / B1 / B3); warm starts (effnet_32khz_v0, Perch-like init).

## Evaluation extensions

- Done: unseen-species embeddings (100 species x 10 clips), Giant Otters call types (retrieval ROC-AUC).
- To do: per-species breakdown (head vs tail, rare-in-POW species), a second soundscape set that is never
  used for selection, calibration / threshold-free F1, seed spread for the new metrics.

## Open questions for research queries

1. Small-scale proxies that predict large-scale supervised audio training outcomes; scaling laws in classes
   and examples per class for transfer to unseen classes.  (sent)
2. Synthetic soundscape / scene composition from isolated events for bird sound and SED (Scaper-style), and
   use of recordist-provided background species.  (sent)
3. Pseudolabel ensembling / self-training (noisy student) for bird sound with soft labels and thresholds.
4. Long-tail handling in fine-grained audio classification (sampling vs loss re-weighting) with evidence.
