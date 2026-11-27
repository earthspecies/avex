# scaling_and_small_proxies

model: gpt-6-sol | effort: high | web: True | status: completed | 164s | tokens: {"input_tokens": 141487, "input_tokens_details": {"cache_write_tokens": 4987, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 4987}, "cached_tokens": 0}, "output_tokens": 8370, "

## Question

Context: supervised training of an audio classifier for animal sounds (CNN on log-mel spectrograms; thousands of fine-grained species classes; the embedding is later used for few-shot transfer to species never seen in training and for retrieval). We have a small "fast" benchmark (48 classes, about 500 recordings per class, minutes of training) and want to (a) measure scaling laws and (b) know when findings on small subsets predict what happens in a full-scale run (about 15,000 classes, 1.5 million recordings).

Questions, with primary sources and concrete numbers where they exist:
1. Scaling with number of classes versus examples per class for TRANSFER quality of the learned embedding (linear probe / few-shot / retrieval on unseen classes): what do controlled studies find in vision (e.g. ImageNet subset studies, "which dataset attributes matter for transfer", fine-grained label granularity) and in audio / bioacoustics (Perch 1.0/2.0 label-granularity ablations, BirdNET, AudioSet subset studies, BEATs/AST data scaling)? Is breadth (more classes) or depth (more examples per class) more valuable at a fixed total number of examples, and does fine-grained label granularity matter?
2. Evidence on how well small-data / short-schedule proxy experiments predict rankings at full scale (hyperparameter and data-recipe transfer): e.g. proxy tasks in NAS, "scaling down" studies, learning-curve extrapolation with power laws, and known failure cases (regularisation, augmentation strength, learning rate, label-noise methods whose benefit flips sign with scale).
3. Practical recipes for building a small proxy that mimics full-run dynamics: long-tailed class distribution, many distractor classes with few examples, equal optimisation steps per example, label-noise rate matching.
4. Functional forms used to fit and extrapolate (power law with offset, etc.) and how many scale points are needed for a usable prediction.
Finish with a short, ranked list of concrete experiment designs for our setting (which subset sizes to run, what to hold constant, what to predict before running) and state which claims are well supported versus speculative. List sources with URLs.

## Answer

## Bottom line

**Do not treat 48 classes × ~500 recordings as a miniature of 15,000 classes × 1.5 million recordings.** The full run has roughly **313 times as many classes but only ~100 recordings per class on average**, versus ~500 in the fast benchmark. For *transfer embeddings*, the best-supported conclusion is that **both class breadth and examples per class matter, with an optimum that depends on the task and data**—not that breadth always wins. The strongest directly relevant bioacoustic ablation finds substantially better transfer from **species-level than order-level supervision**, holding the Xeno-Canto audio fixed. A small benchmark is useful for screening, but its ability to rank full-scale recipes must itself be measured. ([arxiv.org](https://arxiv.org/abs/2508.04665))

### 1. What scales transfer quality?

**Controlled vision results disagree on a universal breadth-versus-depth rule.**

- Huh *et al.* compared ImageNet subsets at fixed budgets of **125k, 250k and 500k images**: 1,000 classes with fewer images each versus fewer classes with 1,000 each. PASCAL/SUN transfer was broadly similar. At 500k, PASCAL scores were **57.0 versus 57.1** (more classes versus more examples/class); at 250k, **52.5 versus 54.8**. They also found relatively modest transfer losses from collapsing 1,000 labels to **127 coarse labels**—but evaluated different downstream tasks from novel-species few-shot recognition. ([arxiv.org](https://arxiv.org/pdf/1608.08614))
- On a **38,400-image** fixed budget, Sbaï *et al.* found mini-ImageNet **5-way, 5-shot** transfer peaked near **384 base classes × 100 images**, about **five percentage points** above the standard **64 × 600** allocation. Their fine-grained CUB target favored *still more classes and fewer examples*; the optimum changed with the backbone and few-shot method. Relabeling a *fixed set of images* by splitting or merging classes could also help or hurt depending on the starting allocation: label structure is not merely a proxy for collecting more images. ([ecva.net](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123610579.pdf))
- Zhang *et al.* trained ResNet-18 on balanced ImageNet grids of **1k–100k images** and **2–1,000 classes**, then linear-probed six targets. At fixed image count, **too few classes and too few examples/class both lost**. Their *model-based* prediction of an approximately constant optimal class-to-examples ratio used a **5k-image, three-allocation pilot** to choose class counts for **50k and 100k** runs. That is encouraging evidence for piloting an allocation—not an established square-root rule for long-tailed bioacoustics. A separate fixed-**1M**-image study found at most about **two points** of gain moving from **1,000 to 2,000 classes**, with little consistent gain thereafter. ([proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2023/file/ca9567d8ef6b2ea2da0d7eed57b933ee-Paper-Conference.pdf))

**Bioacoustics provides a particularly pertinent granularity test.** Perch 2.0 Appendix C.1 retrained the same Xeno-Canto-only setup after collapsing species labels. Its BEANS transfer scores were:

| Training labels | Classes | BEANS accuracy | BEANS mAP |
|---|---:|---:|---:|
| Species | 10,906 | **0.837** | **0.398** |
| Genus | 2,398 | 0.820 | 0.389 |
| Family | 249 | 0.761 | 0.318 |
| Order | 41 | 0.608 | 0.217 |

This supports **fine-grained supervisory labels at fixed audio**, not the stronger proposition that spending a fixed *recording-acquisition* budget on breadth always beats depth. The appendix prose says performance degrades as labels become “more granular”; **its table and the paper’s discussion show the reverse**, so the numerical table is the unambiguous evidence. Perch 1.0 versus 2.0 is *not* a controlled size ablation: 2.0 combines **1,542,778 recordings, 14,795 classes** with changed data, objectives and augmentations. Its evaluation explicitly includes **one-shot retrieval and 16-example-per-class linear transfer**, which are closer to your intended use than training-class accuracy. ([arxiv.org](https://arxiv.org/abs/2508.04665))

BirdNET/Perch global bird embeddings outperformed an **89-species regional** model on novel bioacoustic tasks, but the models differed in both class coverage **and amount of audio**; this is corroboration for broad pretraining, **not** a fixed-budget breadth test. A 2026 AudioSet-ontology preprint reports positive associations for both classes and samples, and a stronger association for classes, but its subsets simultaneously change acoustic content and sample counts and it evaluates **full fine-tuning**, not frozen-embedding transfer. For example, its animal subset has **81,237 clips/65 classes**; its full subset **1,716,492/527**. Treat its breadth comparison as **weak, confounded evidence**. ([nature.com](https://www.nature.com/articles/s41598-023-49989-z?error=cookies_not_supported&code=5688bf74-8842-412a-91d3-284ac45ce4e6))

**AST, PANNs and BEATs establish data-scale effects, not your requested fixed-budget trade-off.** PANNs’ AudioSet CNN14 tagging mAP was **0.278 on ~20k** balanced clips with mixup versus **0.431 on ~1.9M**; at **50%, 80%, 100%** of full data it was **0.406, 0.426, 0.431**. AST without ImageNet initialization scored **0.148 on ~22k** versus **0.366 on ~2M** AudioSet clips; *with* initialization, **0.347 versus 0.459**. BEATs uses full AudioSet for representation pretraining and compares subsequent ~20k versus ~2M fine-tuning, so that comparison must **not** be read as a pretraining-breadth or unseen-species transfer ablation. ([personalpages.surrey.ac.uk](https://personalpages.surrey.ac.uk/w.wang/papers/KongCIWWP_TASLP_2020_postprint.pdf))

### 2. Can a fast proxy rank full-scale recipes?

**Sometimes, but there is no justified correlation number to borrow for this pipeline.** In NAS, EcoNAS tested **50 architectures** under reductions in samples, epochs, image resolution and CNN width. At comparable iteration budgets, **more distinct training samples with fewer epochs** preserved architecture rankings better than fewer samples with more epochs; reducing width was generally more reliable than reducing resolution. Its reported search reduction was **8 versus 3,150 GPU-days**—a result about its NAS procedure, *not* a guarantee for audio recipe selection. “Scaling Down Deep Learning with MNIST-1D” shows that a **4,000-sample, 40-dimensional** task reproduces several research phenomena; it does **not** validate full-scale hyperparameter rankings. ([openaccess.thecvf.com](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhou_EcoNAS_Finding_Proxies_for_Economical_Neural_Architecture_Search_CVPR_2020_paper.pdf))

**Known mechanisms for rank reversals:**

- **Augmentation:** RandAugment measured different optimal strengths as dataset and model size changed; its authors explicitly found that tuning strength on a small proxy can be suboptimal at scale. ([proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2020/file/d85b63ef0ccb114d0a3bb7b7d808028f-Paper.pdf))
- **Sampling/regularisation and evaluation distribution:** On AudioSet, full balancing raised public-test mAP from **0.4210 to 0.4352**, but lowered a separate evaluation set from **0.3297 to 0.3249**; partial balancing did better than full balancing on both. Even a recipe’s apparent *sign* depends on what is evaluated. ([arxiv.org](https://arxiv.org/abs/2307.00079))
- **Noise and schedule:** Networks can first learn clean-label structure and later memorise wrong labels. Thus an early checkpoint can miss a noise-handling method’s eventual benefit—or apparent early benefit can disappear. This is a **reason to test for a crossover**, not evidence that a particular method will flip in your data. ([proceedings.neurips.cc](https://proceedings.neurips.cc/paper/2020/hash/ea89621bee7c88b2c5be6681c8ef4906-Abstract.html?utm_source=openai))
- **Learning rate:** A shortened run ends at a different point in its warm-up/decay schedule; changing dataset size also changes updates per epoch. Consequently, transferring an LR ranking without matching *exposures and schedule position* is an inference with weak support, not a finding established by the cited NAS study.

### 3. A proxy that tests the relevant dynamics

**Recommendations—experimental design inferences, not published bioacoustic optima:**

1. **Freeze the target first.** Hold out entire species from pretraining and evaluate the *same* recordings, species splits and support/query episodes throughout: frozen linear probe (**1, 5, 16 shots**), one-shot retrieval (**mAP/recall@k**), and taxon/source-stratified results. Separate recordings from the same uploader, site or source recording across splits; retain difficult near relatives and unrelated taxa. Perch’s 16-shot and retrieval protocols offer relevant precedents. ([arxiv.org](https://arxiv.org/abs/2508.04665))
2. **Measure two different questions separately.** For *allocation at fixed recordings*, try approximately **24,576 recordings** as **48×512, 192×128, 384×64, 768×32, 1,536×16** where real class counts permit. This varies classes against examples/class. For *scale*, use nested budgets of about **24k, 49k, 98k, 197k, 393k**, preserving a specified sampling policy; optionally add **~786k** before 1.5M. **Never duplicate scarce species to make an ostensibly balanced cell**—mark infeasible cells, and run a second grid with the real long tail.
3. **Match exposures, not just wall time.** Keep backbone, log-mel frontend, window selection, batch size, loss definition and evaluation fixed. For budget \(N\), batch \(B\), and \(E\) passes, use roughly \(EN/B\) optimizer steps; log both cumulative examples and updates, and compare checkpoints at common *passes* and schedule fractions. Add a **fixed-update** control to expose differences caused by repeated examples. Do not assume that a 2-epoch result ranks methods as a completed run would.
4. **Represent the deployment distribution.** In a separate long-tail proxy, sample actual per-species recording counts, taxa, recording sources and weak-window labels; include hundreds or thousands of low-count *distractor* classes. Estimate missing/wrong-label rates on a stratified audit by taxon, frequency and source; preserve those patterns in subsets rather than injecting only uniform random flips. Test natural, class-balanced and intermediate sampling, because balancing’s effect is evaluation-dependent. ([arxiv.org](https://arxiv.org/abs/2307.00079))

### 4. Fits, scale points, and a falsifiable prediction

For each **fixed recipe, allocation policy and completed training schedule**, start with the empirical *power law with floor* for transfer error,
\[
e(N)=e_\infty+aN^{-\alpha},\qquad a,\alpha>0.
\]
Fit bounded transfer metrics on their error scale (or use a bounded/link-function fit); inspect residuals and repeat across seeds and held-out species. Hoiem *et al.* found this extended power law useful but warned that its **individual fitted parameters are unstable**. Hestness *et al.* describe small-data, power-law and eventual saturation regimes: do not fit all three as though they were one regime. For breadth–depth experiments, retain **both \(K\) and recordings/class \(n\)** (\(N\approx Kn\)); an \(N\)-only curve cannot answer your allocation question. ([proceedings.mlr.press](https://proceedings.mlr.press/v139/hoiem21a/hoiem21a.pdf))

**Three points can identify three curve parameters algebraically; they do not validate an extrapolation.** Zhang *et al.* demonstrate a specific three-allocation pilot predicting a preferred class count at 10–20× data, under their assumptions. For *your* transfer metric, use **at least 4–6 log-spaced budgets as a practical proposal**, fit without the largest one, and report its held-out prediction error and uncertainty before extrapolating. The proposed **393k→1.5M** final extrapolation is ~**3.8×**, much less hazardous than **24k→1.5M** (~**61×**), but remains unvalidated until a larger run is observed. Prefer an uncertainty interval to a single promised score; probabilistic learning-curve work explicitly tests interval coverage, and short-schedule curve extrapolation has used ensembles of curve families rather than assuming one shape. ([proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2023/file/ca9567d8ef6b2ea2da0d7eed57b933ee-Paper-Conference.pdf))

## Ranked experiments to run

1. **Highest value—validate the proxy itself:** Run **4–8 materially different recipes** at **24k, ~98k and ~393k**, at both early and completed schedules; *before* the larger runs, record predicted rankings and scores. Report **Kendall/Spearman ranking, pairwise sign reversals, and regret from selecting the proxy’s winner**, with species/seed uncertainty. **Well supported as a validation method; its outcome is unknown.**
2. **Fixed-budget breadth–depth grid:** Use the **24,576-recording allocations above**, repeat at ~98k with feasible allocations, and score only unseen-species transfer. Include same-audio **species-versus-genus/family label collapse** to disentangle granularity from audio coverage. **Strong motivation from vision and Perch; bioacoustic optimum unknown.**
3. **Long-tail bridge:** At **~98k and ~393k**, compare balanced versus natural-tail classes, with and without rare distractors; audit and match label noise and source mix. **Strong motivation; the best sampling/noise recipe is uncertain.**
4. **Extrapolation gate:** Pre-register each recipe’s \(e(1.5\mathrm{M})\), interval and predicted winner using completed **24k–393k** runs; check against ~786k if affordable *before* committing to one full recipe. **Power-law fitting is established; an accurate unseen-species 15k-class forecast is speculative.**

### Primary sources and URLs

- Huh *et al.*, *What makes ImageNet good for transfer learning?* https://arxiv.org/pdf/1608.08614
- Sbaï *et al.*, *Impact of base dataset design on few-shot image classification.* https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123610579.pdf
- Zhang *et al.*, *On the Trade-off of Intra-/Inter-class Diversity for Supervised Pre-training.* https://proceedings.neurips.cc/paper_files/paper/2023/file/ca9567d8ef6b2ea2da0d7eed57b933ee-Paper-Conference.pdf
- Pegeot *et al.*, *A Comprehensive Study of Transfer Learning Under Constraints.* https://openaccess.thecvf.com/content/ICCV2023W/RCV/papers/Pegeot_A_Comprehensive_Study_of_Transfer_Learning_Under_Constraints_ICCVW_2023_paper.pdf
- *Perch 2.0: The Bittern Lesson for Bioacoustics.* https://arxiv.org/abs/2508.04665
- Ghani *et al.*, *Global birdsong embeddings enable superior transfer learning for bioacoustic classification.* https://www.nature.com/articles/s41598-023-49989-z
- *How Class Ontology and Data Scale Affect Audio Transfer Learning* **(preprint; confounded subset comparisons).** https://arxiv.org/abs/2603.25476
- Kong *et al.*, *PANNs.* https://personalpages.surrey.ac.uk/w.wang/papers/KongCIWWP_TASLP_2020_postprint.pdf
- Gong *et al.*, *AST.* https://www.isca-archive.org/interspeech_2021/gong21b_interspeech.pdf
- Chen *et al.*, *BEATs.* https://proceedings.mlr.press/v202/chen23ag/chen23ag.pdf
- Zhou *et al.*, *EcoNAS.* https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhou_EcoNAS_Finding_Proxies_for_Economical_Neural_Architecture_Search_CVPR_2020_paper.pdf
- Cubuk *et al.*, *RandAugment.* https://proceedings.neurips.cc/paper_files/paper/2020/file/d85b63ef0ccb114d0a3bb7d808028f-Paper.pdf
- Moore *et al.*, *Dataset balancing can hurt model performance.* https://arxiv.org/abs/2307.00079
- *Early-Learning Regularization Prevents Memorization of Noisy Labels.* https://proceedings.neurips.cc/paper_files/paper/2020/file/ea89621bee7c88b2c5be6681c8ef4906-Paper.pdf
- Hoiem *et al.*, *Learning Curves for Analysis of Deep Networks.* https://proceedings.mlr.press/v139/hoiem21a/hoiem21a.pdf
- Hestness *et al.*, *Deep Learning Scaling is Predictable, Empirically.* https://arxiv.org/abs/1712.00409
- Harvey *et al.*, *A Probabilistic Method to Predict Classifier Accuracy on Larger Datasets given Small Pilot Data.* https://proceedings.mlr.press/v225/harvey23a.html
- Domhan *et al.*, *Speeding Up Automatic Hyperparameter Optimization … by Extrapolation of Learning Curves.* https://ijcai.org/proceedings/2015/487
- Greydanus and Kobak, *Scaling Down Deep Learning with MNIST-1D.* https://proceedings.mlr.press/v235/greydanus24a.html

## Sources

- https://arxiv.org/abs/2508.04665
- https://arxiv.org/pdf/1608.08614
- https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123610579.pdf
- https://proceedings.neurips.cc/paper_files/paper/2023/file/ca9567d8ef6b2ea2da0d7eed57b933ee-Paper-Conference.pdf
- https://www.nature.com/articles/s41598-023-49989-z?error=cookies_not_supported&code=5688bf74-8842-412a-91d3-284ac45ce4e6
- https://personalpages.surrey.ac.uk/w.wang/papers/KongCIWWP_TASLP_2020_postprint.pdf
- https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhou_EcoNAS_Finding_Proxies_for_Economical_Neural_Architecture_Search_CVPR_2020_paper.pdf
- https://proceedings.neurips.cc/paper_files/paper/2020/file/d85b63ef0ccb114d0a3bb7b7d808028f-Paper.pdf
- https://arxiv.org/abs/2307.00079
- https://proceedings.neurips.cc/paper/2020/hash/ea89621bee7c88b2c5be6681c8ef4906-Abstract.html?utm_source=openai
- https://proceedings.mlr.press/v139/hoiem21a/hoiem21a.pdf
