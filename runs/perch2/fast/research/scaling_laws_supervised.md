# scaling_laws_supervised

model: gpt-6-sol | effort: medium | web: True | status: completed | 79s | tokens: {"input_tokens": 94057, "input_tokens_details": {"cache_write_tokens": 5094, "cache_write_tokens_details": {"ttl_12h_tokens": 0, "ttl_30m_tokens": 5094}, "cached_tokens": 0}, "output_tokens": 4671, "o

## Question

I am designing a study of scaling laws for supervised representation learning in bioacoustics (bird and animal sound classifiers trained on weakly labelled focal recordings), in the spirit of Kaplan et al. 2020 'Scaling Laws for Neural Language Models' (arXiv 2001.08361). Axes: number of classes (species) S, labelled recordings per class R, optimisation steps / compute C, and backbone size N. Outcomes: (a) held-out accuracy / cmAP on a fixed set of classes, (b) the same classes under domain shift (soundscape recordings), (c) transfer of the frozen embedding to unseen classes and to non-species tasks (individual ID, call type), measured by retrieval. Please answer concisely with citations: 1) Which published works fit joint power laws in number of classes and samples per class, or study 'more classes vs more images per class' at fixed budget, for supervised pretraining and transfer (e.g. Huh et al. 2016, Kornblith et al., Sun et al. JFT-300M, Kolesnikov BiT, Hernandez et al. 2021 'Scaling laws for transfer', Mikami et al., Abnar et al. 2021 'Exploring the limits of large scale pre-training', Rosenfeld et al. 2020 'A constructive prediction of the generalization error across scales', Hoiem et al. learning curves, Bahri et al. 2021 'Explaining neural scaling laws', Fang et al. 'Does progress on ImageNet transfer')? For each give the functional form fitted and the main empirical exponents or conclusions. 2) What functional forms would you recommend for error as a joint function of S and R (and C), including how to model an irreducible floor and the regime where compute rather than data is limiting; how did Kaplan et al. and Rosenfeld et al. handle joint dependence and extrapolation, and how do they validate predictions at held-out scales? 3) Methodological pitfalls: early stopping vs fixed budgets, nested vs resampled class subsets, seeds needed, metric choice (error vs log-odds vs loss), saturation of bounded metrics, how to fit (log-space least squares vs nonlinear), and how to report extrapolation error. 4) Any scaling-law or data-scaling studies specific to audio or bioacoustics (BirdNET, Perch, BirdSet, AudioSet-scale studies, speech SSL data scaling). 5) Three analyses that would make such a paper more than a set of curves (e.g. a compute-optimal class/sample allocation frontier, predicting a full-scale model's transfer from small runs, diversity-vs-depth exchange rates, effective-data transfer measures).

## Answer

**Bottom line.** I would treat this as a test of *whether class diversity and within-class depth have separable scaling effects*, not assume a joint power law. The closest fixed-budget experiment, Huh et al., found little transfer difference between more ImageNet classes and more images per class. Published joint fits largely concern **model size × total data**, not **classes × recordings per class**; that gap is a credible contribution for bioacoustics. ([arxiv.org](https://arxiv.org/pdf/1608.08614))

### 1. What the prior work establishes

| Work | Form or comparison | Relevant finding |
|---|---|---|
| **Huh et al. (2016)** | Fixed image budgets: 1,000 classes × 125/250/500 images versus 125/250/500 classes × 1,000 images. **No power-law fit.** | Transfer was broadly similar; extra images/class slightly helped PASCAL detection, with no consistent advantage on SUN. This is the most direct precedent for an \(S\)-versus-\(R\) experiment. ([arxiv.org](https://arxiv.org/pdf/1608.08614)) |
| **Kornblith et al.; Fang et al.** | Relate upstream accuracy to transfer; **not \(S,R\) fits**. | Kornblith reports correlations \(r=0.99\) for frozen features and \(0.96\) for fine-tuning across its image benchmarks, but training choices can improve upstream accuracy while harming frozen features. Fang finds that higher ImageNet accuracy does **not** consistently improve six practical-domain datasets. ([arxiv.org](https://arxiv.org/abs/1805.08974?utm_source=openai)) |
| **Sun et al.; Kolesnikov et al. (BiT)** | Scale supervised pretraining data and evaluate transfer; **no separate class/depth exponent**. | Sun reports approximately logarithmic performance gains with JFT data volume (300M images, >375M noisy labels). BiT shows strong transfer across downstream regimes from one example/class upward. Neither identifies an \(S\)-versus-\(R\) exchange rate. ([arxiv.org](https://arxiv.org/abs/1707.02968?utm_source=openai)) |
| **Rosenfeld et al. (2020); Hoiem et al. (2021)** | Respectively, joint model/data error \(e\simeq aD^{-\alpha}+bN^{-\beta}+e_\infty\), with an additional random-guess transition; and single-axis \(e(n)=e_\infty+\eta n^\gamma\). | Useful *forms*, not published \(S,R\) exponents. Hoiem cautions that the fitted curve parameters can be unstable even when the curve fits well. ([arxiv.org](https://arxiv.org/pdf/1909.12673)) |
| **Hernandez et al.; Mikami et al.; Abnar et al.** | Effective transferred target data \(D_T=kD_F^\alpha N^\beta\); synthetic-pretraining-data transfer error \(e\simeq Dn^{-\alpha}+C\); downstream versus upstream error \(e_{\rm down}=k e_{\rm up}^{\alpha}+e_{\rm IR}\), respectively. | Hernandez finds \((\alpha,\beta)=(0.18,0.38)\) for text→Python and \((0.096,0.38)\) for mixed text/code→Python—not audio or supervised frozen transfer. Mikami’s \(C\) is a **transfer-gap constant**, not training compute. Abnar demonstrates downstream saturation; its exponent is task-dependent. ([arxiv.org](https://arxiv.org/pdf/2102.01293)) |
| **Bahri et al.** | Theory and experiments distinguish variance- and resolution-limited data/model regimes. | A reason to expect *changing slopes*, rather than claim one universal exponent. ([arxiv.org](https://arxiv.org/abs/2102.06701?utm_source=openai)) |

### 2. Forms I would preregister

Let \(e_j\) be error for **one fixed evaluation task and class set** \(j\), and \(D=SR\) only for a balanced training design. My proposed, deliberately competing fits are:

\[
\begin{aligned}
\text{separable:}\quad
e_j&=e_{\infty,j}+a_jS^{-p_j}+b_jR^{-q_j},\\
\text{interaction:}\quad
e_j&=e_{\infty,j}+a_jS^{-p_j}+b_jR^{-q_j}
                    +d_jS^{-u_j}R^{-v_j},\\
\text{total-data null:}\quad
e_j&=e_{\infty,j}+h_j(SR)^{-t_j}.
\end{aligned}
\]

These are **recommendations, not reported bioacoustic laws**. Compare them on held-out \(S,R\) combinations: if the total-data null suffices, a claimed diversity effect is unsupported. Add \(b_NN^{-\beta}\) only where backbone size varies independently. Fit a separate, nonnegative *limiting error* for each focal, shifted, and retrieval task; a fitted floor is an extrapolated property of this pipeline, **not an established Bayes error**. Rosenfeld’s random-guess envelope is worth comparing if the smallest runs are near chance. For downstream versus upstream error, Abnar’s offset form is another baseline, but it cannot reveal whether \(S\) or \(R\) caused an improvement. ([arxiv.org](https://arxiv.org/pdf/1909.12673))

**Keep data and optimization distinct.** Record unique recordings, sampled windows, steps, batch size, epochs/reuse, and measured training FLOPs. At finite compute, compare an empirically fitted optimization penalty or smooth bottleneck transition against the data-limited surface; do not interpret a slope obtained from undertrained large datasets as a data exponent. Kaplan’s *language-model loss* fit was
\[
L(N,D)=\left[(N_c/N)^{\alpha_N/\alpha_D}+D_c/D\right]^{\alpha_D},
\]
with joint-fit \(\alpha_N=0.076,\alpha_D=0.103\); it separately modelled finite-step learning and a compute-efficient frontier. Those numerical exponents should **not** be ported to classification. Rosenfeld instead fitted joint model/data error, then predicted configurations larger on **both axes** than its fit region: one ImageNet example, trained on configurations up to \(N/16,D/8\), had mean relative prediction divergence **4.5%** (SD **4.7%**). Reproduce that *blocked-scale* test, not merely random held-out points. ([arxiv.org](https://arxiv.org/pdf/2001.08361))

### 3. Design and fitting pitfalls

- **Stopping changes the question.** Report both a common-step/compute comparison and a sufficiently trained, validation-selected comparison. Use a validation set—not test loss—for checkpoint selection; show learning curves so that an apparent \(S,R\) slope is not simply different convergence or recording reuse. Kaplan’s finite-data result explicitly uses early stopping. ([arxiv.org](https://arxiv.org/pdf/2001.08361))
- **Subset variance is not seed variance.** Use nested recording subsets for clean paired scale comparisons, but repeat independently sampled *class subsets* to estimate dependence on which species were chosen. Repeat training seeds within representative cells (a practical starting design is **≥3 seeds and ≥5 class draws**, with intervals reported, not a literature-derived minimum). Keep held-out evaluation species and recordings fixed; split related clips by original recording, and where possible by site/recordist, before windowing. Huh’s fixed-budget comparison sampled both classes and images, illustrating why composition must be documented. ([arxiv.org](https://arxiv.org/pdf/1608.08614))
- **Specify the outcome before fitting.** For a fixed closed-set task, fit error \(1-\text{accuracy}\), plus cross-entropy as a diagnostic. For multilabel soundscapes, report classwise AP/cmAP on an unchanged label set and prevalence, rather than presume \(1-\mathrm{cmAP}\) has the same chance level or power-law behavior as top-1 error. For retrieval, fix gallery size, identities/classes, queries, and the precise recall@\(k\)/mAP definition. Bounded metrics saturate: compare raw-error/floor fits with log-error or log-odds diagnostics, and do not take \(\log(e-\hat e_\infty)\) as if an uncertain fitted floor were known. Abnar explicitly examines transformation sensitivity. ([arxiv.org](https://arxiv.org/abs/2403.10380?utm_source=openai))
- **Fit and audit predictions.** Use constrained nonlinear fitting on the original metric with uncertainty-aware weights, and a log-space fit as a sensitivity analysis: they optimize different residuals. Hold out the upper-right \(S,R,N\) scales and at least one entire budget contour. Report signed and absolute errors in **metric points**, relative error where its denominator is meaningful, intervals across class draws/seeds, and the distance and directions extrapolated. Rosenfeld distinguishes cross-validation across configurations from genuine larger-scale extrapolation. ([arxiv.org](https://arxiv.org/pdf/1909.12673))

### 4. Audio evidence and the opportunity

BirdNET’s 2021 study trained a **984-species** classifier using **226,078 selected files**, approximately **1.5M three-second spectrograms**, and at most **3,500 spectrograms/class**; its observation that more samples did not help applies to *that pipeline*, not a general \(R\) exponent. BirdSet supplies **>6,800 training hours**, nearly **10,000 classes**, and **>400 hours** across eight strongly labelled evaluation sets suitable for focal-to-soundscape tests. Perch 2.0 trains on **14,597 species labels** plus 198 sound-event classes and evaluates transferable embeddings; its label-granularity ablation is pertinent, though it is **not** a controlled fixed-\(SR\) scaling fit. SurfPerch’s bird/reef/unrelated-audio mixing likewise suggests that source composition matters. AudioSet-scale vision/audio work and speech SSL—including XLS-R’s **436,000 hours across 128 languages**—demonstrate scale, but do not supply the requested supervised bioacoustic \(S,R\) exponents. ([doi.org](https://doi.org/10.1016/J.ECOINF.2021.101236?utm_source=openai))

### 5. Three analyses beyond curves

1. **Compute- and annotation-optimal frontier:** under measured FLOPs and acquisition costs, find the best \(S,R,N,\) steps for *each* target; test whether the focal optimum differs from shifted and retrieval optima.
2. **Blinded full-scale forecast:** freeze the fitted law using only small runs, publish predictions and intervals for reserved full-scale focal, soundscape, unseen-species, individual-ID, and call-type evaluations, then reveal errors by axis.
3. **Diversity/depth exchange rates and effective transfer data:** on fixed-budget contours, estimate how many additional recordings/class compensate for fewer species *for each outcome*. Separately express a pretrained embedding’s retrieval gain as the number of target-labelled examples needed by a specified baseline to match it—an operational adaptation of Hernandez’s effective-data idea, not an assumption that source species are interchangeable. ([arxiv.org](https://arxiv.org/pdf/1608.08614))

**Primary-source URLs relied on:**
Scaling and transfer: https://arxiv.org/abs/2001.08361 · https://arxiv.org/abs/1909.12673 · https://arxiv.org/abs/1608.08614 · https://arxiv.org/abs/1805.08974 · https://arxiv.org/abs/2010.16402 · https://arxiv.org/abs/1707.02968 · https://arxiv.org/abs/1912.11370 · https://arxiv.org/abs/2102.01293 · https://arxiv.org/abs/2108.11018 · https://arxiv.org/abs/2110.02095 · https://arxiv.org/abs/2102.06701 · https://proceedings.mlr.press/v139/hoiem21a.html · https://arxiv.org/abs/2301.04644
Audio/bioacoustics: https://doi.org/10.1016/j.ecoinf.2021.101236 · https://arxiv.org/abs/2403.10380 · https://arxiv.org/abs/2508.04665 · https://arxiv.org/abs/2404.16436 · https://arxiv.org/abs/2111.09296

## Sources

- https://arxiv.org/pdf/1608.08614
- https://arxiv.org/abs/1805.08974?utm_source=openai
- https://arxiv.org/abs/1707.02968?utm_source=openai
- https://arxiv.org/pdf/1909.12673
- https://arxiv.org/pdf/2102.01293
- https://arxiv.org/abs/2102.06701?utm_source=openai
- https://arxiv.org/pdf/2001.08361
- https://arxiv.org/abs/2403.10380?utm_source=openai
- https://doi.org/10.1016/J.ECOINF.2021.101236?utm_source=openai
