# Fast-mode hill-climb log (POW species; managed by the main session since 2026-11-26 08:15 UTC)

Score = mean(val cmAP, POW cmAP), linear species head. Reference = BCE + BirdCODE pseudolabels, 30 passes.
Tools: scripts/perch2/fast_exp.py (make / collect), fast_submit.sh (cap 5 jobs named hc-*), fast_wait.sh.
Budget: 5 H100s for the climb + 1 for the full run (perch2-full-pseudo-bce).

## Noise floor (3 seeds of the reference)
score 0.665 / 0.673 / 0.684 (mean 0.674, range 0.019); POW cmAP 0.603-0.631; val cmAP 0.726-0.737.
Same seed, different transport: 0.674 vs 0.673. => single-run differences under ~0.02 are noise.

## Reviewer points to honour (two Opus reviews of the backlog)
- POW is both the target and the selection signal: confirm every claimed win with a second seed; report val and POW separately.
- 5 s-only crops also see ~33% more examples per step (10 s batches drop half the loaded items): report as "length + examples".
- num_prototypes=0 is a placebo (prototype head is stop-gradient): any effect there is noise.
- At 30 passes the learning rate is the knob most likely to exceed noise; wins may not transfer to the long run.
- Do not combine within-noise "wins"; combine only changes that each beat the seed spread.
- OPEN QUESTION for the user: was the BirdCODE detector trained or tuned on POW / Powdermill data? If so pseudolabel gains on POW are partly leakage.

## Done
- b_minsc06 (pseudolabel_min_score 0.6): WORSE, POW cmAP 0.539 (-0.08).
- b_crop1 (pseudo_crop_prob 1.0): within noise (0.680).
- x_noise_p50 (32 kHz noise pool p=0.5, without audioset_v1 folder): within noise, top of range (0.682, POW 0.635).
- x_filetransport: equivalent to reference (transport only).

## Queued / running (first round)
a_len5, b_extra0, c_drop02, d_nosrc, e_weak, c_mix0, d_noproto (placebo), x_noise_p80, c_lr3e4, d_noaux, e_audioset, c_mix3, c_lr1e3

## Next candidates (decide from first-round results)
- seed replicates of anything above 0.69; a_len5_s1; noise pool with audioset_v1 + second seed; c_lr2e3 if lr 1e-3 wins;
  mixup alpha/beta (more mixing) if mix3 wins; b_crop0; e_as_nohead; cap 1000 (flag as more compute).

## Update 08:30 UTC
- User: BirdCODE did NOT train on POW (it may have been tuned on validation data, as we do). Pseudolabelling is a priority direction.
- b_extra0 (no background species): WORSE, POW cmAP 0.517 (-0.10). a_len5 (5 s only): 0.688, val cmAP 0.747 (+0.010 over best seed); seed 1 queued.
- External research (runs/perch2/fast/research/soundscape_generalisation_levers.md): real background p=0.5 at SNR 3-30 dB; 7.5% no-call
  examples; gain; light SpecAugment; no mixup at the end; POW is BirdSet's validation soundscape set.
- New knobs: nocall_prob, gain.{prob,db}, specaug.*, noise_max_files, --noise-only.
- Queued: a_len5_s1, r_noise_snr3_30 (noise reference: 9 dirs, p=0.5, SNR 3-30), r_nocall, r_gain, r_specaug.
- Noise scale/diversity study (all p=0.5, SNR 3-30): n_scale_100 / 1000 / 10000 (random subsets of the 9-dir pool; full pool =
  r_noise_snr3_30); n_div_* = one source family, 1000 files each: soundscape (silentcities), audioset, wham, ships, urban.

## Update 09:15 UTC
- New eval parts: unseen-species embeddings (reserved list: configs/data_configs/perch2/fastmode_heldout_species.json),
  Giant Otters call types (first value 0.771 retrieval ROC-AUC), val cmAP restricted to POW species (for species-set runs).
- Unseen-species embeddings: weak labels / no-background-species runs score HIGHER (P@1 0.263 / 0.228 vs 0.192-0.225 for the
  reference seeds; retrieval 0.732 vs 0.711-0.721). Replicating (s_weak_s1).
- lr 1e-3: 0.687 (POW 0.639, best so far) -> seed 1 queued. 5 s only seed 1: 0.670 (not replicated). Noise: no clear gain yet.
- Species sets built (species_sets/*.json); fixed-budget grid queued: 48x500 (reference), g_192x128, g_384x64, g_768x32, g_1536x16.
- xeno-canto background species: 43% of POW-species XC recordings have a list (8,319; 2.5 species each); a GBIF-mapped column
  `background_species_gbif` exists. Research answer recommends: mask listed-but-undetected species instead of treating them as
  negatives; keep unlisted detector positives; lower threshold for listed species (needs frame scores).
- Research answers: scaling_and_small_proxies.md, synthetic_scenes_and_background_labels.md.

## Update 10:15 UTC - speed
- Step timing ([TIMING] lines in the trainer log): steady state is NOT data-bound (wait ~1 ms/step, compute ~205 ms/step); compute
  drops to ~135 ms when the loader is idle (contention); each loader epoch starts with a 13-20 s stall; first 50 steps cost ~1 min.
- NFS mirror of the fast-mode audio staged (39.6 GB, ~/esp-data-dev/perch2/audio_mirror; AVEX_AUDIO_MIRROR in the job scripts).
  Reads: GCS 129 windows/s per process (6.1 ms CPU) vs NFS 896 cold / 3,616 cached (1.5 / 0.8 ms CPU).
- Evaluation cache (~/esp-data-dev/perch2/eval_cache): POW, unseen species, otters, Dartmouth as int16 arrays; those four parts
  went from ~170 s to ~39 s; numbers reproduce (POW cmAP 0.6034 vs 0.6033, Dartmouth 0.7391 vs 0.7393).
- Speed probes queued (reference setting, 3 loader epochs x 10 passes): p_w22, p_w10, p_w10_nocompile, p_w6_t16.
- Breadth vs depth, first point: g_192x128 -> unseen-species P@1 0.345 (vs ~0.21), otters 0.80, but POW 0.527 and POW-species val
  cmAP 0.705 (vs ~0.73).

## Update 11:10 UTC
- Speed: new defaults = 3 loader epochs x 10 passes, 6 workers x 16 threads, NFS mirror, evaluation cache.
  Probes: training 684-758 s (was 929 s), evaluation ~113 s (was 217 s) -> ~13-14 min per run (was ~19). Worker count
  (22 / 10 / 6) and compile on/off made little difference.
- Job script retries a run that dies in its first 4 minutes (SemLock start-up hazard; hit g_768x32 twice).
- Large-species-set runs: evaluation scores at most 4,000 val clips (all POW-species clips kept) and computes val embedding
  metrics on POW-species clips only (K-means with 1,536 clusters stalled g_1536x16's evaluation).
- lr 1e-3 seed 1: POW 0.625 / Dartmouth 0.740 (two-seed mean POW 0.632, Dartmouth 0.741 vs reference 0.617 / 0.737): small.
- q_bg_mask (first run): POW 0.602, Dartmouth 0.736 - no gain. mixup n=3: Dartmouth 0.748, POW 0.612.
- Frame-score conversion: first job failed (GCS client not fork-safe); resubmitted with spawn.
- In queue: q_extra1/2/8, q_bg_soft/pos, m_* (7 mixup variants + off-last-20%), sc_* (6 scene variants), k_* (7 scaling runs),
  g_768x32_r3.

## Update 13:15 UTC - scaling runs, replicates, next block
- Scaling page: https://claude.ai/artifact/L8bhDvsq659J7Rn2UYpQ4U (built by scratchpad extract.py + build_page.py from the result JSONs).
  Depth (48 species, cap 50/125/250/500/1000): val 0.650/0.697/0.720/0.730/0.741, POW 0.568/0.576/0.606/0.617/0.626,
  unseen-species P@1 0.160 -> 0.21. Breadth (128/species; 48/96/192/384 species): unseen P@1 0.186/0.237/0.343/0.415,
  POW 0.610/0.588/0.524/0.485, Dartmouth (POW species) 0.720/0.690/0.676/0.602.
  Back-fill evaluation done for a_base_s2, g_192x128, g_384x64, g_1536x16 (job 108855); g_192x128 POW-species val is 0.661 with
  the capped val set (0.705 was the older, uncapped evaluation) - only compare numbers from the current evaluation code.
- Replicates (seed 1): m_off80 POW 0.590 (first 0.630, NOT replicated); unseen P@1 0.245/0.249 and otters 0.765/0.775 replicate.
  sc_noisebed POW 0.621 (first 0.644, not replicated); low transfer replicates. d_noaux: Dartmouth 0.747/0.752 and unseen P@1
  0.163/0.168 both replicate (aux heads cost ~0.01 Dartmouth, buy ~0.05 unseen P@1). c_mix0 replicates (POW 0.52, otters 0.77-0.80).
  sc_p50: Dartmouth 0.749/0.751 in both seeds. m_n4_p80 (4 signals, p~0.8): POW 0.647, Dartmouth 0.749, but val 0.697,
  unseen P@1 0.113, otters 0.706 -> mixing strength is a soundscape-vs-transfer dial.
- Frame-score events at threshold 0.2 for the 48 POW species: 5.48M events, 635k recordings with events
  (~/esp-data-dev/perch2/birdcode_pseudolabels/birdcode_frames_thr020_pow48, job 108854). The spawn Pool version looped on
  SemLock errors for 1h45 without output (/dev/shm wipe); now 8 plain subprocesses, 20 min.
- Queued (15): pl_f40 (control: frames at 0.4, no NMS) / pl_f30 / pl_f20 (+ seed 1 of 0.3 and 0.2); m_n4p80_off80 / _off50,
  m_off50, m_off90, m_n4p80_s1, m_n3 (seed 1; c_mix3 is seed 42); sc_p50_k4, sc_p50_snrwide, sc_p50_pad1, sc_p100.

## Update 14:10 UTC - pseudolabel thresholds, mean teacher, research round 3, plan
- Run cost: 13.6 min wall (train ~12 min, eval ~1.7 min) -> ~22 runs/hour on 5 GPUs.
- Frame-event thresholds: pl_f40 (control, no NMS) = reference (val 0.730, POW 0.614, Dartmouth 0.742) -> conversion is valid.
  0.3: val 0.714/0.716, POW 0.607/0.637, Dartmouth 0.737/0.740. 0.2: val 0.711/0.710, POW 0.626/0.592, Dartmouth 0.725/0.734.
  Hard lower thresholds: no soundscape gain, val -0.015. Next for pseudolabels: soft targets / teacher-student, not thresholds.
- Mean teacher implemented (multihead_strategy.py; default off): loss_weights.mt_logit (student on the mix -> union of EMA-teacher
  sigmoid outputs on the unmixed clips, all examples), loss_weights.mt_embed (cosine to weight-averaged teacher embeddings),
  mean_teacher.{ema,ramp_steps}. Queued: mt_l1, mt_e1, mt_l1_e1, mt_l3, mt_l1_ema999. NOT yet verified to run.
- Research (research/*.md): breadth_vs_retention (BiT: 21k classes at a 1k-class step budget is worse, longer schedule recovers;
  broad encoder + target-specific head/sampling is the winning-solution pattern), mixup_transfer_tradeoff (trade-off not
  documented in bioacoustics; Perch 2.0 = mix early, clean phase 2; PSLA mix prob 0.5 optimum), pseudolabel_strategies (soft
  targets, mask listed secondaries, pseudolabelled unlabelled SOUNDSCAPES mixed into focal clips was the largest BirdCLEF 2024/25
  gain; 2-3 teacher rounds then saturation), aux_supervision_transfer (MetaPerch location/season/background heads: BirdSet AUROC
  0.891 -> 0.906; species labels beat genus/family; AudioSet mix helps individual-ID / repertoire).
- Made, to queue after the current batch: s_384_x2 / s_384_x4 / s_48_x2 (step budget: is the breadth cost on trained species a
  step effect?), v_384_mix0 / v_384_n4p80 / v_384_off80 / v_384_noaux (do the 48-species trade-offs hold at 384 species?).

## Update 14:20 UTC - soundscape pseudolabels (noisy student), mean teacher first result
- mt_l1 (mean-teacher label consistency): POW 0.660 (best so far), Dartmouth 0.745, val 0.724, unseen P@1 0.166. Seed 1 queued.
- Mixup: m_n4p80_off80 val 0.745 / POW 0.629 / Dartmouth 0.726 / unseen 0.212; m_n4p80_s1 POW 0.605 (first 0.647), Dartmouth
  0.753, unseen 0.118; m_off50 POW 0.572, otters 0.780; m_off90 ~ reference with unseen 0.237; m_n3 seed 1 ~ reference.
- Soundscape pseudolabels: scripts/perch2/build_soundscape_pseudolabels.py + jobs/perch2/soundscape_pseudolabels.sh.
  Store ~/esp-data-dev/perch2/soundscape_pseudo/dart_holdout_ens8: Dartmouth, the 36 sites never scored (402 recordings,
  24,120 ten-second windows, 15 GB int16), teacher = mean sigmoid of 8 fast models (base x3, lr1e3 x2, sc_p50 x2, m_n4_p80).
  Quality vs annotations (measurement only): cmAP 0.625 over 36 species; precision/recall 0.36/0.92 @0.1, 0.56/0.88 @0.2,
  0.67/0.84 @0.3, 0.80/0.78 @0.5; 68% of 5 s halves contain a trained species (1.10 per half), 9% only other species.
  Worst species AP: Colaptes auratus 0.11, Sitta carolinensis 0.12. dart_holdout_oracle = same audio with the true labels.
- Training hook: audio_config.extra_config.ss_store / ss_prob / ss_mode (replace|add) / ss_floor / ss_hard / ss_min_conf /
  ss_snr_db (Collater._inject_soundscapes; soft targets via max in index_set_bce). NOT yet verified to run.
- Queued: ss_r25, ss_a25, ss_r25_oracle (upper bound), ss_a25_nolabel (audio only, control), ss_r50, ss_r10, ss_a50,
  ss_r25_hard05, ss_r25_conf05, ss_r25_s1, ss_r25_mt; and mt_l1_s1, s_384_x2/x4, s_48_x2, v_384_{mix0,n4p80,off80,noaux}.
- bioacoustic-ssl corpora (NASA BioSCape = South Africa, S2L = California, A2O, marine): little overlap with the 48 POW
  species; candidates once the benchmark has more species (S2L first; needs Earthdata login).

## Update 15:10 UTC - overnight plan (user asleep; keep 5 GPUs busy, explore broadly, scale one level when a recipe is ready)
- More results: mt_e1 (embedding consistency) val 0.731 / POW 0.637 / Dartmouth 0.743 / unseen 0.206 / otters 0.755 (no transfer
  cost); mt_l1_e1 0.735 / 0.644 / 0.745 / 0.190 / 0.765; mt_l3 POW 0.639, otters 0.711; mt_l1_ema999 POW 0.588 (slow teacher bad
  at 2.7k steps). Scenes: pad1 Dartmouth 0.754, snrwide 0.749, k4 0.744, p100 0.748 with weak transfer -> sc_p50 (+pad 1 s) is the
  scene setting to keep.
- New code (all default-off, NOT yet verified to run): loss_weights.koleo; init_checkpoint tolerates head-size mismatch;
  data.fine_labels (+ head "fine", loss_weights.fine); data.longtail_alpha / longtail_min; data.resample_power;
  data.upsample_threshold / upsample_max_repeats; species lists lt384_powtail.json / lt384_powhead.json.
- Research: imagenet_dinov3_tricks.md (order: union targets [have], source head weight, KoLeo 0.1 on kNN embedding, late
  self-distillation, two-view consistency; EMA weights worth a check). finegrained_longtail_multiphase timed out -> resend.
- Made, to queue: d_src05/1/3, kl_003/01/03, p2_384to48(+_lr2,_short), e_as, f_fine, f_fine2, lt_tail_nat/sqrt/bal/up64,
  lt_head_nat/sqrt.

## Update 16:20 UTC - soundscape pseudolabels, step budget, new losses; file-based queue
- Queue is now a file: runs/perch2/fast/queue.txt, served by scripts/perch2/fast_queue.sh (edit the file to add/reorder).
- Soundscape pseudolabels (Dartmouth sites never scored; reference Dartmouth 0.735-0.739, POW 0.603-0.631):
  ss_r25 0.750 / POW 0.615; ss_r25_s1 0.748 / 0.604; ss_r10 0.758 / 0.596; ss_r50 0.744 / 0.598; ss_a25 0.749 / 0.627;
  ss_a50 0.750 / 0.613; hard@0.5 0.755 / 0.589; confident-only 0.753 / 0.623; ORACLE labels 0.772 / 0.600;
  audio only, no labels (add) 0.702 / 0.630. -> in-domain gain +0.013 (oracle +0.035), none on POW; unlabelled soundscape audio
  as background HURTS the same-domain score (-0.035): birds in the bed become false negatives. Unseen P@1 0.23-0.245 for all.
- Step budget: s_48_x2 POW 0.646 / Dartmouth 0.749 / val 0.736; s_384_x2 POW 0.549 (1x: 0.485), POW-species val 0.689 (0.631),
  Dartmouth 0.674 (0.602), unseen P@1 0.404 (0.415) -> most of the breadth cost on trained species is a step-budget effect.
  384-species runs take 26-30 min (not 14): audio not in the NFS mirror + larger val.
- Mean teacher replicate mt_l1_s1: POW 0.641, Dartmouth 0.748 (two seeds 0.660/0.641, 0.745/0.748) ~ same size as 2x steps.
- f_fine (species x call-type head): unseen P@1 0.264, POW 0.600, Dartmouth 0.733. kl_01 (KoLeo 0.1): unseen 0.240, POW 0.628,
  Dartmouth 0.741. Both code paths run.
- 384-species checks: v_384_mix0 POW 0.390 (0.485 with mixup), unseen 0.419; v_384_noaux Dartmouth 0.620 (+0.02-0.03),
  unseen 0.387 (-0.03): both same sign as at 48 species. v_384_n4p80: everything worse (48 species: soundscape up) -> heavy
  mixing does NOT transfer to more classes at equal steps. v_384_off80: POW 0.433, unseen 0.414.
- New code (unverified): adaptive species sampling (audio extra adapt_prob / adapt_gamma; strategy writes difficulty file),
  AudioSet source for the pseudolabel store (SS_SOURCE=audioset), long_tail_upsample transform via data.longtail_upsample=[t, r].

## 16:50 UTC update (21 runs since 15:36)

Reference (3 seeds): POW 0.603-0.631, Dartmouth 0.735-0.739, unseen P@1 0.195-0.228, otters 0.732-0.747.

- **Steps x breadth (main result)**: s_384_x4 (384 sp x 128, 4x steps): POW 0.604, Dart 0.730, vpow 0.725,
  unseen 0.373, otters 0.783. So at 4x steps the 384-species model matches the 48-species reference on
  soundscapes while keeping most of the transfer gain. Unseen P@1 drifts down with steps
  (0.415 / 0.404 / 0.373 at 1x/2x/4x; 48 sp: 0.21 -> 0.187 at 2x): long training specialises.
- **AudioSet data mix (e_as)**: unseen 0.269, otters 0.816, POW 0.622, Dart 0.741. Best transfer at no soundscape cost. Needs a seed.
- **ss_r25_mt** (Dartmouth pseudolabels + mean teacher): Dart 0.764 (best so far), POW 0.621, unseen 0.222.
- **mt_l1_x2**: Dart 0.762, POW 0.652, unseen 0.168 (mean teacher and steps add up on soundscapes, both cost transfer).
- Mean-teacher seeds: mt_e1_s1 POW 0.589 (first seed 0.637, not replicated); mt_le_s1 0.631/0.743.
  Logit mean teacher: POW 0.660/0.641, Dart 0.745/0.748 over 2 seeds - holds.
- Fine labels: unseen 0.264/0.254 (replicates), Dart 0.733/0.718, POW 0.600/0.595 (small soundscape cost).
- KoLeo 0.1: unseen 0.240/0.220, POW 0.628/0.629 -> within noise; 0.03 nothing. Drop.
- r0_kl_fine POW 0.560 (bad); r1 (mt+koleo+fine+scenes) 0.623/0.748/unseen 0.249; r1_noscene 0.620/0.741/0.234.
- Warm start p2_384to48: POW 0.627, Dart 0.744, unseen 0.249, otters 0.771 (keeps a little of the 384 transfer).
- d_src1: otters 0.796, unseen 0.225, soundscapes unchanged.
- AudioSet pseudolabel pool: teacher has a >=0.5 label on only 9% of halves (83% >=0.1: noisy soft tails).
  as_r25 Dart 0.719 / POW 0.598 (hurts), as_a25 0.731 / 0.618, otters 0.783. Not a replacement for in-domain soundscapes.
- Long tail (384 sp, POW species in the tail, alpha 0.7): natural POW 0.269 / Dart 0.393 / vpow 0.411;
  sqrt resampling 0.294 / 0.458 / 0.496; adaptive p=0.25 0.284 / 0.412 / 0.460. POW in head: 0.504 / 0.598 / 0.674.
  Unseen 0.35-0.37 everywhere. bal / up64 pending.
- ad_p25 at 48 balanced species: neutral (as expected, nothing is rare).

Queued 16:50: round-2 teacher store (dart_holdout_r2 from 8 students), e_as follow-ups (seed, x2, +mt, +fine, +ss+mt),
scale-up A = 384 x 128 at 4x steps (+as, +mt, +ss+mt, +as+fine, all, seed), scale-up B = 96 x 500 (baseline vs as+ss+mt, 2 seeds each).

## 18:20 UTC update

- **Scale-up B (96 sp x 500, 5.6k steps)**: baseline POW 0.636 / Dart 0.759 / unseen 0.265 / otters 0.765 (above the 48-species
  reference on every metric). Recipe AudioSet + Dartmouth pseudolabels + mean teacher: 0.630 / 0.764 / 0.295 / 0.842, val 0.720 vs 0.741.
  Seeds and ablations (as only, ss+mt only, as+ss) queued.
- e_as replicates: unseen 0.269 / 0.255, otters 0.816 / 0.808, soundscapes at reference. e_as_mt: no extra soundscape gain (0.625 / 0.738).
- Weight EMA: 0.998 = final weights (cosine LR ends at 0, nothing to average). 0.9995 EMA model: soundscapes poor (POW 0.457)
  but unseen 0.292 -> earlier-in-training weights transfer better; consistent with transfer falling as steps grow.
- Long tail: alp-data long_tail_upsample (thr 64, max 4x): POW 0.378 / Dart 0.544 / vpow 0.557 vs natural 0.269 / 0.393 / 0.411;
  balanced 0.306 / 0.464. BUT upsampling made 1.73x more rows = 1.73x steps (1144 vs 663 batches/epoch); step-matched controls queued
  (lt_tail_nat_x17, lt_tail_sqrt_x17). Unseen falls 0.367 -> 0.328 with upsampling.
- Backbone at 48 sp: B0 POW 0.576 / Dart 0.722; B1 0.599 / 0.729; B3 (ref) ~0.617 / 0.737; unseen equal (0.22-0.23).
- s_48_x05: Dart 0.714 (steps: 0.5x 0.714, 1x 0.737, 2x 0.749).
- Round-2 teacher (8 best students): pseudolabel cmAP 0.627 vs 0.625 round 1; ss_r2_r25 Dart 0.752 = round 1. No gain from iterating.
- ss_r25_mt_s1 Dart 0.754 (s0 0.764). p2_384to48_lr2: unseen 0.283, soundscapes below reference. AdamW wd 0.01 neutral.

## 19:55 UTC update

- **96 sp x 500 ablation** (baseline POW 0.636 / Dart 0.759 / unseen 0.265 / otters 0.765):
  ss+mt 0.665 / 0.776 / 0.262 / 0.769 (best soundscapes so far); AudioSet 0.600 / 0.749 / 0.285 / 0.831;
  AudioSet+ss+mt 0.630 / 0.764 / 0.295 / 0.842. The two parts compose: pseudolabels+mean teacher -> soundscapes,
  AudioSet -> transfer, and AudioSet costs ~0.03 on soundscapes.
- **384 sp x 128 at 4x steps** (baseline 0.604 / 0.730 / 0.373 / 0.783): +AudioSet 0.572 / 0.698 / 0.378 / 0.830 (same pattern,
  soundscape cost, otters gain, unseen unchanged); +mean teacher 0.608 / 0.720 / 0.362 (no gain at this scale).
- **Long tail, step-matched** (POW species in tail): natural x1.7 steps 0.300 / Dart 0.471; sqrt x1.7 0.373 / 0.506;
  long_tail_upsample 0.378 / 0.544. So ~0.03 of the upsample gain was steps; resampling itself gives +0.07 POW, and the
  alp-data rule is best on Dartmouth. Unseen: 0.359 / 0.351 / 0.328 (resampling costs a little transfer).
- 48 sp: e_as_ssmt 0.613 / 0.762 / 0.262 / 0.821; e_as_x2 Dart 0.755, unseen 0.233; e_as_fine unseen 0.265 (no stacking with fine).
- EMA 0.999 at 384 sp: unseen 0.406 vs 0.396 student, soundscapes -0.005: negligible.

## 21:30 UTC update

- **96 sp x 500, two seeds** (POW / Dart / unseen / otters):
  baseline 0.636, 0.624 / 0.759, 0.754 / 0.265, 0.277 / 0.765, 0.774
  ss+mt    0.665, 0.663 / 0.776, 0.772 / 0.262, 0.251 / 0.769, 0.776   -> +0.03 POW, +0.018 Dart, replicated
  as+ss+mt 0.630, 0.653 / 0.764, 0.764 / 0.295, 0.302 / 0.842, 0.829   -> +0.03 unseen, +0.07 otters, soundscapes >= baseline
  ss+mt+fine (1 seed) 0.643 / 0.775 / 0.313 / 0.763
- **384 sp x 128 x4** : baseline seeds 0.604, 0.596 / 0.730, 0.721 / 0.373, 0.360. ss+mt 0.627 / 0.700 / 0.379 (POW up, Dart down);
  as+fine 0.548 / 0.701 / 0.407 / 0.831. Recipe gains on soundscapes are smaller / less consistent here than at 96 x 500.
- ss_r25_mt_x2 (48 sp): Dart 0.772 = the oracle-label run at 1x; unseen 0.196.
- Queued: 192 sp x 500 (baseline, ss+mt+fine, as+ss+mt+fine), 96 x 500 fine seeds.

## 00:45 UTC (27 Nov) update: full-model evaluation, BirdCODE teacher, range filter, A100s

- Full run, checkpoint epoch 24/45, BirdSet zero-shot (7 sets, POW excluded), linear head: cmAP 0.464, AUROC 0.899
  (Perch 2.0: 0.431 / 0.908; BirdCODE ~0.50 cmAP from its chart). Prototype head ~0.445. Top-1 0.550 is over all 15k classes
  (not the BirdSet protocol); in-set top-1 added, rerun on epoch 28 queued.
- Retrieval suite (6144-d embedding): BirdSet retrieval ROC-AUC mean 0.748 = Perch 2.0 0.748. Individual-ID / repertoire:
  behind Perch 2.0 by 0.03-0.13 on bird individual ID (pipit 0.65/0.67 vs 0.72/0.70, chiffchaff 0.64/0.72 vs 0.73/0.85,
  little owl 0.905 vs 0.956, zebra finch ID 0.617 vs 0.651); otters ~equal (0.568/0.868 vs 0.576/0.876). BEANS failed (shm wipe).
- BirdCODE as Dartmouth teacher: cmAP 0.676 (its clip pooling) / 0.650 (max frame) vs our 8-model ensemble 0.624.
  9,422 classes, 5,364 reach 0.05 somewhere in the pool; floor probability ~0.014.
- Range filter (iNat geomodel 2.35, point-in-polygon as in BirdCODE LSI): wrongly removes Common Raven, which is annotated
  at Dartmouth -> added BUFFER_KM; rerunning with 0 and 150 km on the BirdCODE store.
- Queue daemon now also uses up to 5 A100s while no one else has jobs there (ha-* jobs; auto cancel + requeue).

## 01:00 UTC (27 Nov): neighbour context and range filter on pseudolabels (label quality vs Dartmouth annotations)

- Context rules (402 recordings x 120 five-second segments). Own ensemble: none 0.624 cmAP; mean of +-4 neighbours blended 0.5: 0.649;
  x recording-max^0.5: 0.649; both: 0.661 (P@0.3 0.668 -> 0.776 at equal recall). Neighbour MAX (rescue) hurts precision, cmAP flat.
  BirdCODE (range-masked): none 0.666; +-4 mean blend 0.686; recording-max scaling 0.684 but destroys recall at fixed thresholds
  (BirdCODE probabilities are low: recall 0.19 at 0.5, 0.66 at 0.3).
- Range filter on BirdCODE's 5,364 active classes at Dartmouth: removes 4,057-4,108 classes; 21% of labels >= 0.1, only 0.4% of labels >= 0.5.
  Open-vocabulary precision@0.1 0.256 -> 0.326. False exclusion: Common Raven (iNat map is valid but does not cover the sites, even at
  150 km) -> evidence override (KEEP_N segments >= KEEP_THR).
- BirdCLEF-2021 paper: neighbours enter a GBDT as the candidate's probability at lags +-1..6 plus lat/lon/month/site frequency; no ablation.
- Stores: dart_holdout_birdcode(_geok, _geok_ctx), dart_holdout_ens8_ctx / _ctxm; 96 x 500 runs queued on each.
- A100 runs are ~2.5x slower than H100 (12 CPUs per GPU).

## 01:15 UTC (27 Nov)

- 192 sp x 500: baseline POW 0.639 / Dart 0.758 / unseen 0.323 / otters 0.778; ss+mt+fine 0.664 / 0.763 / 0.376 / 0.786;
  as+ss+mt+fine 0.658 / 0.764 / 0.368 / 0.835. Recipe holds at 192 (single seeds).
- 96 x 500 single components (baseline 0.636,0.624 / 0.759,0.754 / 0.265,0.277 / 0.765,0.774): mt only 0.655 / 0.761 / 0.246 / 0.760;
  ss only 0.641 / 0.773 / 0.287 / 0.779; src1 only 0.633 / 0.758 / 0.308 / 0.817. So: pseudolabels -> Dartmouth, mean teacher -> POW,
  recording-ID weight -> transfer. as+ss+mt+fine: 0.617 / 0.770 / 0.348 / 0.827.
- Paper-rule grid on labels: neighbour support / top-k / rescue give <= +0.007 cmAP (own teacher) and hurt BirdCODE; neighbour-mean
  blending stays the best rule.
- Range-mask evidence override (>= 0.3 in >= 50 segments) kept raven but also 4 European species BirdCODE hallucinates confidently
  (Turdus merula, Erithacus rubecula, Certhia familiaris, Caprimulgus europaeus) -> do NOT use the override; plain mask is the standard.
- 01:01 A100 pull-back fired (another job of the user started there): 5 ha-* jobs cancelled and requeued.

## 01:45 UTC (27 Nov): infrastructure

- A100 pull-back now only for OTHER users' jobs. Fast runs resume from the last epoch checkpoint (teacher EMA / step counter not restored).
- Outputs archived to gs://foundation-models/perch2-recreation/{multihead_phase1_pseudo_bce,fast/<name>/<ts>}; intermediate checkpoints of
  finished fast runs are moved (upload, size check, delete) by jobs/perch2/offload_checkpoints.sh.
- Speed review from the step timers: 48 / 96 species on H100 are GPU-bound (wait 1%, 220-280 ms/step; mean teacher +20%).
  192 species is ~50% loader-bound (audio not in the NFS mirror) -> staging the 192 and 384 sets. A100 is GPU-bound at ~520 ms/step (2x H100).
  In-training validation (11% of a run, loader-bound at ~2 s/step) switched off for new fast configs; EMA evaluation (8% of mean-teacher runs) now opt-in.

## Paper thread: scaling laws for supervised bioacoustics (started 27 Nov, user request; secondary to the recipe)

- Grid L_S{S}_R{R}: S in 12..1536, R in {32,125,500}, 30 passes over each recording, floor 2,700 steps, baseline recipe.
  Existing cells under the same rule: 48x500 (3 seeds), 96x500 (2), 192x500 (2).
- Research note (research/scaling_laws_supervised.md): no published S x R joint fit exists (Huh et al. 2016 is the closest: classes vs
  images at fixed budget, no fit, little difference). Pre-register competing forms and compare on held-out cells:
  separable e = e_inf + a S^-p + b R^-q ; interaction (+ d S^-u R^-v) ; total-data null e = e_inf + h (S R)^-t ; Kaplan joint form.
  Fit per outcome; nonlinear fit on the raw metric + log-space sensitivity; blocked-scale holdout (upper-right cells + full model);
  report errors in metric points. Class-draw variance != seed variance: resample the non-POW species at a few cells.
- To build: transfer mini-suite in the fast eval (individual ID / call type, valid at every scale incl. the full model);
  resampled species sets; learning curves from epoch checkpoints (in the bucket); recipe sub-grid (exponent vs intercept);
  blinded forecast of the full-scale model; exchange rate (recordings/species per species doubling) per outcome.

## 03:00 UTC (27 Nov): recipe v1 full-scale run launched; repertoire validation back-fill

- perch2-recipe-v1 (job 109126, 2 H100 DDP, 2 x 128, from scratch, 45 epochs, ~236 ms/step): source 1.0 + mean teacher + Dartmouth
  pseudolabels from our epoch-32 checkpoint (range-masked, 249 classes, 5% of items). Teacher label quality: cmAP 0.607,
  precision/recall 0.55/0.83 @0.1, 0.82 precision @0.5; range mask lifts precision@0.1 to 0.64.
- BirdCODE-labelled runs at 96 sp are WORSE than own-teacher runs (POW 0.646/0.640, Dart 0.752/0.758 vs 0.665/0.663, 0.776/0.772):
  low-probability soft targets. Needs recalibration before use.
- Repertoire validation (5 new sets, group-aware call-type retrieval ROC-AUC, mean): 48 sp reference seeds 0.680 / 0.718 / 0.711
  (noise ~0.02). Breadth: 96x128 0.725, 192x128 0.753, 384x128 0.753, 768x32 0.759, 1536x16 0.774, full model (ep 32) 0.798.
  Recording-ID weight 1.0: 0.756 at 48 sp, 0.777 vs 0.737/0.747 at 96 sp (largest single gain). AudioSet: 0.745/0.744 at 48, 0.758 at 96.
  Mean teacher / pseudolabels: flat to slightly negative (0.726-0.735 at 96). Fine head: flat. Depth at 48 sp: cap 50 0.733 vs cap 1000 0.707.
  Frog set is near chance for every model (0.53-0.60): uninformative so far.

## 05:30 UTC (27 Nov): unseen taxa (BEANS-Zero) by taxonomic distance; branch pushed (929b2dd)

- Full-scale recipe run restarted on unseen-safe data (job 109147; train_unseen + 291-species denylist; 14,748 species).
  21 BEANS-Zero labels still leak (GBIF synonyms, Animal Sound Archive) -> excluded per run by the evaluation;
  future runs: species_sets/beans_zero_unseen_all.json (407 names).
- bzunseen part: matched 10 classes x 5 clips retrieval, grouped per run into new_species / new_genus / new_family.
  Group sizes move with scale as intended (48 sp: 10 / 37 / 290 species; 1536 sp: 137 / 94 / 104).
  Within a run, new_species > new_genus (384x4: 0.840 vs 0.791; 192x500: 0.846 vs 0.791); new_family is NOT lower than new_genus
  (0.826; birds only 0.798) - at small scale it contains every non-bird, so it is an easier, coarser task. Distance levels are
  only comparable within birds and within a run.
  Recipe parts at 96x500 (new_genus / new_family ROC-AUC; baseline 0.754, 0.759 / 0.791, 0.808): source 1.0 0.785 / 0.837;
  AudioSet 0.759 / 0.830; ss+mt 0.748 / 0.802. Mean teacher at 48 sp lowers both (0.722 / 0.757 vs ~0.74 / 0.77).
  Membership changes between runs -> added a fixed "all_birds" set for model-to-model comparison (needs a re-run of the back-fill).

## 06:30 UTC (27 Nov): reference models on the repertoire sets; shift to a MEDIUM tier (1,536 species x 125, 22.5k steps)

- Perch 2.0 on the 5 repertoire validation sets: 0.812 mean ROC-AUC (P@1 0.689) vs our baseline epoch 32 0.798 (0.650);
  ahead on every set by 0.002-0.021. Otters 0.877 (same code) = suite value 0.876. AVEX effnet-all queued (job 109194).
- Recipe v1 (with mean teacher) DIVERGED at full scale (mt loss 23 -> 260, species loss 19 -> 104 by epoch 3); v1b without mean
  teacher is training (job 109168), val acc 0.224 / 0.273 at epochs 1-2 (baseline 0.238 / 0.278).
- Mean teacher at 1,536 sp: mt loss rises through training (15 -> 27) with no gain on any metric; no blow-up in 5.7k steps.
  Hypothesis: the teacher target contradicts the labels (unsure teacher pushes the labelled class down) and the summed BCE over
  thousands of classes amplifies it. New stabilisers (mean_teacher.label_floor / topk / cap_ratio / start_step).
- User direction: the understanding grid is enough for now; test whether the promising small findings scale at medium size,
  incl. mean teacher with pseudolabels and the fine call-type head. Medium tier U_*: baseline L_S1536_R125; + src1, fine,
  src1+fine, AudioSet, ss (full-model teacher store, 10%), ss+mt (plain / label_floor / +topk50 / fully stabilised), recipe.

## 09:05 UTC (27 Nov): budget +8 H100; novel small-scale batch (Z_), medium tier (U_, 1,536 sp x 125), reference models

- Reference on the 5 repertoire sets (mean ROC-AUC): Perch 2.0 0.812, our baseline (ep 32/40) 0.798/0.796, AVEX effnet-all 0.767.
- Baseline finished (45 epochs). Epoch 40 BirdSet 7-set: cmAP 0.477, AUROC 0.899, in-set top-1 0.719 (Perch 2.0: 0.431 / 0.908 / 0.665).
- AUROC mining (fast runs): pseudolabels +0.005, steps and backbone size up; AudioSet in the mix -0.007..-0.009 POW AUROC.
- MEDIUM tier (baseline seeds: POW 0.531/0.538, Dart 0.627/0.630, unseen 0.490/0.502, rep 0.779/0.769):
  * U_ss (Dartmouth pseudolabels from the FULL model, 10%): POW +0.061, Dart +0.057, unseen +0.025, rep -0.006  <- largest effect so far
  * U_ssmt_floor_top50: +0.044 / +0.047 (mean teacher on top subtracts); U_mt_stable: neutral (stable, no gain); plain mt: transfer -0.02
  * U_src1: rep +0.015, unseen -0.030; U_fine: neutral; U_as: POW -0.029, Dart -0.043, rep +0.013
  * U_recipe (AudioSet + ss + src1 + fine): rep 0.803 (+0.024), soundscapes ~0 (AudioSet cancels the pseudolabel gain)
- FAST (96 x 500): reverb 30% POW +0.026 (1 seed), low-pass neutral; same-recording contrastive hurts badly with or without a
  projection head (unseen P@1 -0.07..-0.15: other recordings of the same species are pushed apart) -> dropped;
  asymmetric loss gamma 2: POW -0.034, unseen +0.029; positive-only pseudolabels: Dart -0.056 (the teacher's negatives matter);
  Xeno-Canto strong human labels at 25%: slightly negative everywhere (store is dominated by a few European species);
  AudioSet share 10/class: unseen +0.019, rep +0.012, Dart -0.023.
- Queued: reverb replicates/strength, medium-tier pseudolabel share sweep + seed + with src1 / reverb.
