<div style="display: flex; gap: 12px; margin-bottom: 24px; flex-wrap: wrap; align-items: center;">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; font-weight: 600; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~50 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; font-weight: 600; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# Bias and Calibration in Ad Systems

> This chapter requires reading 12.2 (Billing Models and Core Metrics — how predicted values enter the ranking arithmetic) and 12.4 (Smart Bidding — how the bidding stack consumes pCTR/pCVR predictions layer by layer) first. The chapter connects directly to the ranking models of Part 3: the same model architecture can serve merely as a "ranking key" in recommendation, but in advertising it must serve as a "probability" — this one-word difference gives rise to everything in this chapter.

Suppose you have trained a CTR model with AUC 0.80 — in a recommender system, that is a result to be proud of. Now move it, unchanged, into an ad system. What happens? Very likely a disaster: the model systematically overestimates every ad's true value by a factor of two, the relative order among candidates is perfectly preserved (AUC unchanged), yet every eCPM computation, every bid conversion, and every bill is wrong. Recommender systems penalize "wrong ordering"; ad systems additionally penalize "wrong numbers" — and the latter has almost no seat in the evaluation tables of model papers.

This chapter is the core of Part 12's measurement system, and its subject is one that plays out in industry every day with real money on the line: **Bias and Calibration**. Across the previous chapters, 12.2 established the ruler of eCPM, 12.3 designed the auction mechanisms, and 12.4 let the platform bid on advertisers' behalf — all of these mechanisms consume the model's predicted values. Whether the predictions themselves are accurate, where systematic bias comes from, and how to measure and correct it — that is the "measurement system" this chapter builds. Measurement is the foundation of mechanisms and bidding.

After reading this chapter, you will be able to:

- Distinguish **calibration** from **discrimination**, and explain why a high-AUC model can produce completely unusable eCPMs
- Decompose **position bias** with the examination hypothesis, and compare the applicability and costs of the three debiasing approaches: "position as a feature / IPW / PAL"
- Define **sample selection bias (SSB)** and data sparsity, write down ESMM's entire-space modeling objective and loss, and explain why the CVR tower is "implicitly learned"
- Distinguish **winner’s bias** from **delayed feedback** and explain why selection probabilities and observation windows matter
- Calibrate on an independent validation set with Platt scaling and isotonic regression (PAVA), and assess calibration quality with reliability diagrams, ECE, and PCOC
- Choose between GAUC, PR-AUC, log loss, Brier score, AUUC and Qini for a given evaluation question
- Complete 5 tiered practice problems, working through the full chain from computing ECE by hand to fitting PAVA

---

## 12.5.0 Why Ad Predictions Are Held to a Higher Standard Than Recommendations: From Relative Order to Absolute Values

A strictly increasing transformation preserves order and ties, so AUC stays fixed. Examples include positive rescaling, logs on positive scores and squaring nonnegative scores. A positive scored −1 outranks a negative scored −2. Squaring reverses them and drops AUC from 1 to 0. Clipping both to 0 introduces a tie, giving AUC 0.5 with half credit.

Ad systems break this safe zone. Under conversion-optimized bidding (OCPC/CPA, see 12.4), the platform's ranking arithmetic is:

$$\text{eCPM} = 1000 \cdot \text{pCTR} \cdot \text{pCVR} \cdot \text{Bid}_{\text{CPA}}$$

The **absolute values** of pCTR and pCVR participate directly in the multiplication (a summary of this pattern in AdaCalib, Wei et al., SIGIR 2022). The smart bidding stack of 12.4 goes further: target conversion cost constraints, budget pacing, ROI optimizers — every layer performs arithmetic on these predictions. Each unit of bias in a prediction becomes a unit of error in the money — and "error" here is not a metaphor, but a discrepancy you can verify directly on the bill.

Worse, multiplication amplifies bias. If pCTR is overestimated by 10% and pCVR is overestimated by 10% — each seemingly "acceptable" on its own — the product is overestimated by 21% ($1.1 \times 1.1 = 1.21$). A bidding chain strung together from multiple models, each with decent AUC, can still end with outrageously large calibration bias at the end of the chain — this is the fate of the multi-score multiplication pattern: **excellence in discrimination cannot hide the distortion of calibration; it amplifies it layer by layer**.

This compels a strict distinction between two orthogonal concepts. **Discrimination**: whether the model can rank positives above negatives, measured by AUC-type metrics. **Calibration**: among the samples the model scores 0.7, is it really the case that about 70% are positive — can the absolute values of the predictions be trusted. Neither guarantees the other: the systematic study of Guo et al. (2017) found that modern deep models are generally **overconfident** — as discrimination improves, predictions drift systematically away from the true probabilities. A model with AUC 0.80 that doubles all estimates is the classic case of "perfect ranking, billing disaster."

Suppose a platform doubles its estimate of conversion probability after a click. For an ad with a fixed conversion bid, this doubles the eCPM score if everything else stays the same. An ad previously ranked second may now come first. Even with the same pricing rule, the winner and the rate of budget consumption can change.

### Feeling the Forehead vs. the Thermometer

> Recommendation ranking is like feeling a patient's forehead with your hand: you only need to judge "warmer than usual" — a relative comparison suffices for the conclusion "should you rest." An ad system is like prescribing medicine to a patient: the dosage is computed from the **absolute number** of 38.5°C; overestimate by one degree and the dose doubles. The same "temperature sensing" — recommendation only needs to give an order, advertising must give a number. Everything in this chapter is the engineering of transforming a "forehead-feeling model" into a "thermometer."

> To judge whether your scenario needs discrimination or calibration, look at whether the predicted values enter arithmetic: used only for ranking (recall, recommendation fine-ranking) → discrimination first; used for bidding, billing, budget control, ROI settlement (advertising, LTV modeling) → calibration is a first-class citizen. Industrial ad systems usually need both: first a discrimination-strong backbone model to preserve order, then an independent calibration module on top to preserve fidelity — which is exactly the subject of 12.5.4.

---

## 12.5.1 Position Bias: Click = Seen × Worth Clicking

First consider the oldest and most stubborn of the biases. Ads at position 1 naturally have higher CTR than ads at position 5, and a considerable part of this has nothing to do with "whether the ad is good" and everything to do with "whether the position is good." The trouble is that training data comes from logs of "rankings produced by the current policy": good positions were given to ads the system considered good, so "position effects" and "ad quality" are entangled in the logs, and the model credits the position dividend to the ad itself. This is **position bias**.

The mainstream approach formalizes it as the **examination hypothesis** (also called the browsing hypothesis):

$$P(\text{click}) = P(\text{seen} \mid \text{position}) \cdot P(\text{relevant} \mid \text{user, ad})$$

In one sentence: **click = seen × worth clicking**. It carries two implicit assumptions: whether an item is seen depends only on position; whether it is clicked after being seen is independent of position. The former abstracts "visibility of the impression" as a function of position; the latter leaves "the user's interest judgment" to the ad itself — every debiasing scheme revolves around how to pull these two apart.

**Option 1: position as a feature.** The most widely used practice in industry: feed the position number to the model as a feature and let the data learn it. The problem arises at inference time — position is precisely the **output** of ranking, not an input; when scoring, the ad has not yet been assigned a position, so only a default value can be filled in (e.g., "first place" or "the average position"). Different defaults yield different results, and the effect is suboptimal (an analysis of this dilemma in Guo et al., RecSys 2019). Its advantage is that the implementation cost is nearly zero, and many systems "know it is suboptimal and still use it."

**Option 2: inverse propensity weighting.** **Inverse propensity weighting (IPW)** weights samples at different positions by the reciprocal of the propensity score: samples at later positions, which naturally have low propensity, get high weights; after weighting, a "virtual distribution with no positional preference" is restored. Elegant in theory, the difficulty lies in estimating the **propensity score** — estimating it accurately requires running randomized display traffic (randomly placing ads into positions), and random traffic hurts user experience and revenue. Academic research is abundant; industrial adoption is extremely cautious.

**Option 3: PAL structural decoupling.** The **PAL (position-bias-aware learning)** proposed by Huawei (Guo et al., RecSys 2019) directly splits the model into two multiplicative modules following the examination hypothesis:

$$\text{bCTR} = \text{ProbSeen}(\text{position}) \times \text{pCTR}(\text{user, ad, context})$$

During training the two towers are optimized **jointly**: the product bCTR computes the loss against the real click label and updates end to end; online only the pCTR tower is used — position information stops at training time, and the ProbSeen tower serves only the decomposition role. The pCTR tower thus learns "the probability of ad quality with position effects stripped away." Huawei's A/B tests showed CTR and CVR lifts of **+3%~35%** relative to baseline.

![Position bias and PAL two-tower decoupling](../images/part12-position-bias.svg)

The left figure is the examination hypothesis: position determines the probability of "being seen," and only after being seen does "worth clicking" come into play; the right figure is PAL's two-tower architecture — during training ProbSeen and pCTR multiply to align with the click label, while online only the pCTR tower runs, with position determined by the ranking outcome and not usable as an input.

| Approach | Idea | Strengths | Costs / Risks |
|------|------|------|------------|
| Position as a feature | Position enters the model, learned from data | Simplest to implement, most widespread in industry | Position unknown at inference, default-value dilemma, suboptimal |
| IPW | Weight samples by the reciprocal of propensity scores | Clear theoretical unbiasedness | Propensity scores hard to estimate; random traffic hurts experience |
| PAL | ProbSeen × pCTR two-tower decoupling | Joint training, online only the pCTR tower runs | Depends on the examination hypothesis holding |

Finally, a finer-grained class of modeling. The **cascade model** abandons the assumption of "independent positions": users browse from front to back in order, stop upon clicking, and there is at most one click per session; the probability that a position gets examined depends on the content displayed at positions before it — if an earlier position was clicked away, requests for later positions are never issued at all. The examination hypothesis can be viewed as the "positions independent, content-independent" simplification of the cascade model; cascade modeling is closer to real browsing behavior on search pages, at the cost of greater complexity in model and data processing.

> If left untreated, position bias directly contaminates calibration: what the model learns is "the conditional click probability carrying a positional prior," while online bidding needs "the probability of ad quality free of positional conditions." The gap between the two is the systematic shift on the calibration curve. Keep this foreshadowing in mind — the conclusion of 12.5.4, "debias first, then calibrate," originates exactly here.

---

## 12.5.2 Sample Selection Bias and ESMM: Training Space ≠ Inference Space

The second bias hides in the training pipeline of CVR models. Traditional CVR models are trained on **click samples** — conversion labels can only be produced after a click, naturally. But at inference time? In the eCPM formula, pCVR hangs on **every impression**; the model must score all impressions. Thus **the training space (click space) becomes a proper subset of the inference space (impression space)**, and the two distributions disagree — this is **sample selection bias (SSB)**: you learn patterns in a subspace filtered by the event "the user clicked," yet must extrapolate those patterns to the entire space.

Along with SSB comes **data sparsity (DS)**. Clicks are low-probability events to begin with: in Taobao's public dataset, click samples account for only **about 4%** of all impressions; conversions build on clicks, sparse upon sparse. CVR models have one to three orders of magnitude fewer training samples than CTR models, and direct training easily overfits. SSB skews what the model learns; DS makes the learning unstable — ESMM is the design that takes on both brothers at once.

The starting point of the **ESMM (Entire Space Multi-Task Model)** (Ma et al., Alibaba, SIGIR 2018) is the chain rule of the behavioral sequence:

$$\text{pCTCVR} = \text{pCTR} \times \text{pCVR}$$

For post-click conversion, each impression has a click label and a joint click-and-convert label. A zero joint label can mean either no click or a click without conversion.

![ESMM architecture](../images/part12-esmm.svg)

Both towers use shared embeddings. Their product gives the probability of clicking and converting. Training on impressions helps reduce selection effects from click-only training. A segment without clicks still provides no observed post-click outcomes.

Three details of the architecture are worth chewing on. **First, the two towers share the embedding**: the CVR tower transfers feature representations from the massive CTR samples, and the sparsity problem DS benefits directly. **Second, multiplication instead of division**: if one explicitly divided as $\text{pCVR} = \text{pCTCVR} / \text{pCTR}$, the numerics would blow up when pCTR is small (clicks are inherently low-probability), and the quotient is not guaranteed to fall in $[0,1]$; the multiplicative form naturally avoids both pitfalls. **Third, the loss structure**:

$$\mathcal{L} = \sum_{i \in \mathcal{D}} l_{\text{ctr}}\left(y_i, \hat{y}_i\right) + \sum_{i \in \mathcal{D}} l_{\text{ctcvr}}\left(z_i, \hat{y}_i \cdot \hat{c}_i\right)$$

where $\mathcal{D}$ is the entire impression space, $y_i$ is the click label, $z_i$ is the conversion label, and $\hat{y}_i$, $\hat{c}_i$ are pCTR and pCVR respectively. Note that the loss contains **no direct supervision term for CVR** — pCVR is an intermediate variable, **implicitly learned**: the CVR tower's parameters are updated only by the gradients of $l_{\text{ctcvr}}$ backpropagated through the product, while the CTR tower and the shared embedding are updated by both terms.

How well does it work? On public datasets, the CVR task's AUC improved **absolutely by 2.56%** — consider that in industry, a 0.1% improvement in CTR/CVR models is already considered significant; 2.56% is a rare magnitude; the production dataset scale reached **8.9 billion samples**. Rarer still is the robustness: as the training set shrinks (sampling rate decreases), ESMM's performance remains stable, outperforming oversampling and UNBIAS baselines — the shared embedding's transfer makes it more valuable the sparser the data.

### Written Test First, Then the Interview

> "The interview pass rate" can only be observed among the population filtered by the written test, but when hiring you want to assign "the probability of final employment" to **all applicants**. ESMM's approach: separately compute the written-test pass rate (computable for all applicants) and the "written test + interview" combined pass rate (computable for all applicants); the interview pass rate is implicitly derived as the relationship between the two. Two fully supervisable quantities piece together the unobservable intermediate quantity — this is the entire intuition of entire-space modeling.

> Of 100 applicants, suppose 20 pass a written test and 5 of those pass an interview. The interview pass rate is 5/20. If nobody passes the written test, we cannot estimate the interview pass rate. Likewise at zero pCTR every pCVR gives the same joint probability. Position bias still needs separate treatment.

---

## 12.5.3 Winner's Bias and Delayed Feedback: Two Ways the Labels Themselves Get Contaminated

The third bias is more hidden: it lies not in the sample space but in **the generative process of the labels**. The logs of an auction system record only winners — only ads that win the auction get displayed and get the chance to generate clicks and conversions; the losers' "what if it had been shown to me" is never observed. This is **winner's bias**, the concrete form of selection bias in auction scenarios: the labels used for training and calibration naturally come from the allocation "the system considered optimal" — a biased ledger. The deeper the model learns on this ledger, the larger the bias snowballs — the more the system gives traffic only to ads it likes, the blinder it becomes to the true quality of the other ads.

With **exploration traffic**, give an ad that usually loses a random chance to appear. Log the probability of selecting each ad, too. If A appears with probability 0.9 and B with probability 0.1, a simple average of the logs still favors A. To evaluate a different policy, weight each observation by the target policy’s selection probability divided by the logging policy’s probability. If an ad has zero chance of appearing, the log cannot tell us its click rate.

The fourth bias concerns time. Conversions often occur hours or even days after the click, yet the system cannot wait — this is **delayed feedback**. The core discipline for coping: calibration must specify an explicit **label window** — for example "clicks observed at 1 day, conversions at 7 days" — and take data strictly by the window's convention. Too short a window, and the labels are not yet mature (late-flowing-back conversions are missed), so calibrating on them necessarily underestimates systematically; too long a window, and data timeliness cannot keep up with distribution drift. **Calibrating before the labels have matured is like measuring things with a ruler that is still deforming** — the calibration curve learns not the true base rate, but a "truncated base rate."

![The losing ad has no observed outcome. A conversion that arrives after an early cutoff can be mistaken for a negative.](../images/part12-label-pollution.svg)

Follow the two missing outcomes separately. A losing ad cannot acquire a click label just by waiting longer. A displayed ad that converts on day four can acquire a positive label once a seven-day window matures. For the first problem, check which ads were eligible for exploration. For the second, check when the snapshot was taken.

> These two biases differ in essence from 12.5.1 and 12.5.2: position bias and SSB are problems of the "sample space" (which samples enter training), while winner's bias and delayed feedback are problems of "label generation" (what labels the samples entering training receive). The calibration module is powerless here — it can only faithfully reflect "whatever distribution it is given, that is the distribution it calibrates to." Hence the conclusion of 12.5.4: "debias first, then calibrate" — the order cannot be reversed.

---

## 12.5.4 Calibration Methods and Industrial Practice: A Post-processing Thermostat for Predictions

Now the engineering main course of this chapter. **Calibration** wants this equation:

$$\Pr(Y{=}1 \mid f(x)=p) = p$$

That is, among the samples the model scores $p$, almost exactly $100p\%$ are positive — "say 70% and it really is 70%." First take stock of where the bias comes from. **First, deep models are generally overconfident** (Guo et al., 2017); the stronger the discrimination, the less honest the model need be. **Second, negative sampling shifts the base rate**: when negatives are downsampled at training time (the positive proportion is artificially raised), the model's output reflects **the training distribution's base rate**, not the true online base rate, and deploying it directly necessarily overestimates. **Third, distribution drift**: traffic mix, ad inventory, and user behavior keep changing, and combined with training-serving skew, the ruler measured yesterday is no longer accurate today.

How is calibration quality measured? The **reliability diagram**: bucket the predicted probabilities, with the bucket's mean prediction on the horizontal axis and the bucket's actual positive rate on the vertical axis; points falling on the diagonal mean perfect calibration. The numerical version is the **expected calibration error (ECE)**:

$$\text{ECE} = \sum_{m} \frac{|B_m|}{n}\, \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

where $B_m$ is the $m$-th bucket, $\text{acc}$ is the actual positive rate within the bucket, and $\text{conf}$ is the mean prediction within the bucket. One pitfall to watch for when reading reliability diagrams: sparse high-score buckets (e.g., the 0.9–1.0 range) have very few samples and very high noise; a single point off the diagonal is not necessarily distortion — when reading the plot, overlay the per-bucket sample counts.

![Reliability diagram: overconfidence and isotonic regression correction](../images/part12-calibration.svg)

The red curve is a typical overconfident model: the bucket predicting 0.9 has an actual positive rate of only 0.70, and all buckets sit systematically below the diagonal; after isotonic regression calibration (the green curve), the buckets hug the diagonal and ECE drops markedly.

Two classic post-processing calibration methods, each fitting a different data scale. **Platt scaling**: fit a logistic transform $\hat{p} = \sigma(a \cdot f(x) + b)$ to the raw scores; it has only two parameters and suits small samples where the distortion is a smooth monotonic compression. **Isotonic regression**: fit a free-form monotone step function, solved by **PAVA (Pool Adjacent Violators Algorithm)** — after sorting by prediction, whenever adjacent buckets violate monotonicity, merge and average them, repeatedly merging until the sequence is monotone. It is more flexible and suits large samples, but in sparse regions (extremely high/low score buckets) it easily overfits noise. The shared discipline of both: **after the model is frozen, fit on an independent validation set** — fitting the calibration curve on the training set amounts to letting the curve memorize the training noise and the training base rate, which is biased.

How does industry deploy this? Three landmark cases.

- **Google** (McMahan et al., KDD'13, "Ad Click Prediction: a View from the Trenches"): CTR calibration uses **isotonic regression** — at massive data scale, the flexibility of a step function beats a two-parameter logistic.
- **Facebook** (He et al., ADKDD'14, "Practical Lessons from Predicting Clicks on Ads at Facebook"): instead of isotonic regression, **prior correction** under negative sampling — if negatives are downsampled by ratio $w$, use a closed-form formula to restore the output to the true base rate: $\hat{p}' = \dfrac{\hat{p}}{\hat{p} + (1-\hat{p})/w}$, zero cost, no fitting required.
- **Alimama**: the calibration module is **decoupled** from the prediction/ranking modules — plug-and-play, able to respond to distribution drift independently and quickly; the algorithms evolved along one path — **SIR** (smoothed isotonic regression: bucketing + isotonic + linear scaling) → **Bayes-SIR** (Bayesian priors to solve cold start and sparsity) → **RTW-BSIR** (real-time fluctuation correction, to fight distribution drift) → **PCCEM** (using short-term post-click signals to predict long-term conversions, confronting delayed feedback head-on), deployed online since 2018.

Evaluating calibration cannot stop at one global number. Industrial metric suites usually include: **PCOC** (the ratio of predicted CTR to posterior CTR, the closer to 1 the better), **Cal-N** (a bias measure aggregating multi-cluster PCOC), and **GC-N** (a dimension-weighted calibration metric). ECE looks at the overall shape, PCOC at the overall ratio, Cal-N/GC-N at slices — because **global calibration can mask sliced distortion**: an overall PCOC = 1 may hide one half of the traffic overestimated and the other half underestimated, canceling each other out. AdaCalib (Wei et al., SIGIR 2022) pushes calibration exactly to field-level granularity: a learned family of isotonic functions plus adaptive guidance from posterior statistics, so that every feature slice is calibrated individually.

Finally, the operations perspective — calibration's biggest difference from an ordinary "model module." Calibration **is not a one-off project**: traffic mix and user behavior keep changing, requiring **hourly/daily high-frequency refitting** on recent held-out logs — independent of the much slower cadence of full-model retraining. Online guardrails are needed: continuously monitor the **observed-vs-predicted ratio** (actual CTR ÷ predicted CTR), alerting and triggering refits when the deviation from 1 exceeds a threshold. And **calibrate per segment** (fitting separately by traffic slice, ad industry, device, etc.) to counter the "global masking slices" problem above. Repeat once more this chapter's most important operational discipline: **debias first, then calibrate** — what hurts calibration most is precisely position bias and selection bias; when the labels and samples themselves are biased, the calibration module will only faithfully calibrate the model to that "biased world."

> The engineering charm of the calibration module lies in being "small and fast": it does not touch the backbone model and only corrects the "score → probability" mapping, so it can be refit at high frequency, gray-released independently, and rolled out segment by segment. This is the same philosophy as the "dynamic features vs online learning" discussion of 12.2.4 — pull the fast-changing part out of the slow-changing part, and let each iterate at its own tempo. Mechanisms (12.3) and bidding (12.4) evolve quarterly, backbone models daily, calibration hourly: a mature ad system is an ensemble of many different metronomes.

---

## 12.5.5 What does a higher AUC tell us about a particular request?

Suppose the model ranks every clicked ad above every skipped ad for one busy placement. On a quieter placement it gets every pair backward. A single AUC across both placements can still look good. It includes comparisons between ads that never competed for the same slot.

**Group AUC (GAUC)** starts by deciding which examples belong together. Use a request when the question is about ads competing on one page, or a user or session when the question is about repeated recommendations. Campaign and placement are useful grouping keys for delivery audits. Each group needs at least one positive and one negative example to form a comparison. Exclude groups that have only one label and report what fraction of groups remain.

For each eligible group $g$, compute $\mathrm{AUC}_g$ and choose a weight $w_g$. The weighted average is

$$
\mathrm{GAUC} =
\frac{\sum_{g \in \mathcal{G}_{\mathrm{valid}}} w_g \cdot \mathrm{AUC}_g}
{\sum_{g \in \mathcal{G}_{\mathrm{valid}}} w_g}.
$$

Return to the two placements. Suppose they have 90 and 10 labeled impressions. With equal group weights, the score is $(1 + 0)/2 = 0.50$. With impression weights it becomes $(90 \times 1 + 10 \times 0)/100 = 0.90$. The rankings have stayed exactly the same. Weighting by eligible pairs or business value would answer yet another question. Record the grouping key, weights, eligible fraction and label window with the result.

![Ranking, probability quality, delivery outcomes and causal lift answer four different questions about an ad model.](../images/part12-offline-metric-stack.svg)

Try doubling every predicted click probability in a batch where all predictions are below 0.4. The ordering stays the same, so AUC and GAUC stay the same. Yet each CPC ad’s estimated revenue per thousand impressions doubles at the same bid. Checking the ranking alone would miss a large pricing error.

### Rare conversions and shortlists

When positives are rare, a small false-positive rate can still put many irrelevant ads near the top. **PR-AUC** summarizes precision as recall varies. Report the positive rate alongside it, since a change in traffic mix can change the precision even when the model behaves the same way.

A retrieval stage may keep only $K$ candidates per request. If there are eight relevant items and the top ten contain six of them, **Recall@10** is $6/8 = 75\%$ and **Precision@10** is $6/10 = 60\%$. Compare at the same cutoff and include the latency and cost of passing a larger shortlist to the next stage.

### Probability errors and incremental value

**Log loss** penalizes a confident wrong answer heavily. The **Brier score** measures the mean squared error between predicted probabilities $p_i$ and binary outcomes $y_i$.

$$
\mathrm{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2.
$$

A missed click with $p_i = 0.1$ contributes $(0.1-1)^2 = 0.81$ to the sum. Both scores reflect discrimination and calibration. To locate a problem, inspect ECE by probability bin and the predicted-to-observed ratio (PCOC) by placement, industry and device. Two segments with opposite errors can cancel in the overall average.

Finally, would the customer have converted without the ad? With randomized treatment and holdout data or another credible way to estimate the counterfactual, **area under the uplift curve (AUUC)** and the **Qini coefficient** measure how well a model puts people with greater incremental response first. Attribution records alone cannot establish the missing counterfactual. [Section 12.6](open-closed-loop.md) works through a holdout example.

| Decision | Useful measures | What to keep comparable |
| --- | --- | --- |
| Which candidate should lead a request? | Request GAUC and pooled AUC | Group weights, eligible fraction and label window |
| Which rare events reach the shortlist? | PR-AUC, Precision@K and Recall@K | Base rate, sampling and cutoff |
| Can we use pCTR in a bid? | Log loss or Brier, ECE and PCOC | Mature labels, bins and traffic segments |
| Does a budget change create value? | ROI and CPA by budget, lift tests, AUUC or Qini | Treatment assignment, attribution and observation windows |

A useful review starts with the decision that changed. If a new ranker wins on GAUC but its bids overshoot on mobile traffic, investigate the mobile calibration curve before expanding the budget experiment.

---

## 12.5.6 Measurement Is the Foundation of Mechanisms and Bidding

Today’s predictions determine which ads appear. Those impressions in turn determine which examples are available tomorrow. If the model consistently underestimates one class of ads, it shows them less often. Fewer clicks and conversions from those ads make the error harder to detect when the model next trains.

Check selection probabilities for each class of ads, then check conversion windows. Finally compare predictions with outcomes by placement and audience. One group can be systematically overestimated even when the overall average looks right.

Yet this multiplication still leaves out one more fundamental variable: **how much conversion data the platform can observe at all**. No matter how precise the measurement system is, if conversions happen outside the platform's domain and the labels are incomplete, all that precision is moot. This axis — open-loop versus closed-loop — is where [12.6](open-closed-loop.md) closes out the entire Part 12.

The last perspective is reserved for the convergence of recommendation and advertising. Recommender systems are being "ad-ified": traffic allocation, guaranteed-delivery contracts, diversity constraints — the language of mechanism design is entering recommendation ranking; ad systems are also being "recommendation-ified": mechanism constraints are being written into models for end-to-end learning — the EGA of [8.3](../part8-e2e/e2e-advertising.md) is the attempt to turn "allocation and payment into differentiable networks." But however the two routes converge, they share the same foundation: representation learning (Part 3) + the science of measurement (this chapter). For engineers, understanding "under what conditions a model's score is a probability" is the last lesson in moving from recommendation engineer to ad algorithm engineer — and the prerequisite for the machine's judgments to be entrusted with real money.

---

## Common mistakes in 12.5

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Equating AUC with calibration | Doubling scores before bidding | Strictly increasing maps preserve ranks but can change probabilities | Check PCOC and ECE too |
| 2 | Treating calibration as part of training rather than independent post-processing | "Add a sigmoid to the model's last layer and call it calibrated" | Calibration corrects the "score → probability" mapping and needs high-frequency refitting on an independent validation set; co-training with the backbone contaminates both and cannot keep up with drift | Freeze the backbone, fit the calibration curve on a held-out set, deploy and update independently |
| 3 | Fitting the calibration curve on the training set | "After training converges, run isotonic regression on the training set" | The calibration curve memorizes the training noise and the training base rate, and systematically distorts the moment the online distribution shifts | The calibration curve must be fit on an independent validation set (recent held-out logs) |
| 4 | Ignoring base-rate drift from negative sampling | "Downsample negatives 10× for training, deploy the model output directly" | The training distribution's positive proportion is artificially raised; the output reflects the training base rate, not the online base rate | Closed-form restoration with Facebook-style prior correction, or recalibration on the true distribution after negative sampling |
| 5 | Still feeding position into the pCTR tower when PAL goes live | "Keep the position feature, always fill in rank 1 online" | Position is an output of ranking, not an input; filling in a default makes the model carry the offline positional prior, biasing predictions | PAL inference runs only the pCTR tower; position information stops at the training-time decomposition |
| 6 | Calibrating before the label window has matured | "7-day conversion window, refit calibration on day 3 after launch" | Late conversions have not yet flowed back, labels are systematically low, and the calibration curve learns a truncated, wrong base rate | Fix the label-window convention, and admit only data whose window has matured into the calibration fitting set |
| 7 | Treating higher GAUC as a release decision | “GAUC rose, so increase spend” | Within-group ranking misses calibration errors and organic conversions | Check calibration by segment, PR-AUC and lift in a randomized holdout |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Calibration and discrimination | Strictly increasing maps preserve AUC | High AUC can coexist with poor calibration |
| Bias amplification | $\text{eCPM} = 1000 \cdot \text{pCTR} \cdot \text{pCVR} \cdot \text{Bid}$: multiplying multiple scores amplifies each model's calibration bias | Each model's AUC can be decent while the end of the chain is still severely distorted |
| Position bias | examination hypothesis $P(\text{click}) = P(\text{seen}\mid\text{pos}) \cdot P(\text{relevant}\mid u,a)$; three approaches: position as a feature / IPW / PAL | PAL (Guo et al., RecSys 2019): ProbSeen × pCTR joint training, online only the pCTR tower runs, A/B +3%~35% |
| SSB and ESMM | Supervise clicks and joint clicks with conversions across impressions | Helps with selection and sparsity, but low CTR limits CVR information |
| Winner’s bias and delayed feedback | Unshown ads lack click feedback. Late conversions can be mislabeled as negatives. | Record selection probabilities and wait for a consistent conversion window to close. |
| Calibration methods | Platt scaling (small samples) vs isotonic regression PAVA (large samples, overfits in sparse regions); both require an independent validation set | Google uses isotonic regression, Facebook uses negative-sampling prior correction, Alimama SIR→Bayes-SIR→RTW-BSIR→PCCEM (deployed since 2018) |
| Calibration operations | hourly/daily high-frequency refitting; observed-vs-predicted guardrails; per-segment calibration (PCOC/Cal-N/GC-N) | Debias first, then calibrate — position bias and selection bias hurt calibration most |
| Offline metrics | GAUC measures group ranking, PR-AUC highlights rare positives, log loss and Brier score assess probabilities, and AUUC or Qini summarize uplift | Specify groups, weights, base rates, windows and experiment design |

### Common questions

**Q1: Which matters more in the end, AUC or calibration?**
> A: It depends on what the predictions are used for. When they serve only ranking (recall, recommendation fine-ranking), discrimination comes first — multiplying all scores by a constant is harmless; the moment they enter arithmetic (bidding, billing, budget control), calibration is the line between life and death. The standard posture of industrial ad systems is "a discrimination-strong backbone + independent high-frequency post-hoc calibration" — both, each iterating at its own tempo.

**Q2: ESMM's loss has no CVR term — can the CVR tower really learn anything?**
> The joint loss backpropagates through the product. With $p=\hat y\hat c$, we have $\partial l/\partial\hat c=\hat y\,\partial l/\partial p$. The gradient magnitude depends on the loss, predictions and label.

**Q3: After negative sampling, why can't you trust the model output directly? And how do you fix it?**
> A: Downsampling negatives artificially raises the training distribution's positive proportion, and the model learns probabilities under the "training base rate." Two fixes: the closed-form prior correction $\hat{p}' = \hat{p}/(\hat{p} + (1-\hat{p})/w)$ (Facebook ADKDD'14, $w$ being the negative retention ratio, zero cost); or recalibration on a validation set from the true distribution. The former is fast, the latter stable; industry often runs both in parallel as cross-checks.

**Q4: Does a higher GAUC imply more ad revenue?**
> A higher GAUC shows improved ranking within the specified groups. Estimated click probabilities can still be too high, or attribution may credit purchases that would have happened anyway. Check calibration by segment, then compare spending and incremental outcomes in a randomized holdout.

### Connections to Other Chapters

- **12.2** (billing models and core metrics) — the scale of the eCPM ruler is determined by pCTR; the "regression over ranking" foreshadowing planted in 12.2.4 unfolds in this chapter into a complete calibration methodology.
- **12.3** In standard GSP with equal quality, the next bid and reserve set the price per click. If ranking weights each bid by the ad’s own predicted CTR, first find the bid needed to match the next score.
- **12.4** (smart bidding) — the bidding stack consumes pCTR/pCVR layer by layer, the main battlefield of this chapter's "error propagation chain"; calibration guardrails are the precondition for pacing stability.
- **3.x** (ranking models) — same model architectures, but the ad scenario imposes additional requirements on absolute-value calibration; this chapter can be read as Part 3's "probabilistic completion."
- **8.3** (EGA) — after mechanisms go end-to-end, calibration remains the translation layer from model scores to economic quantities; generative advertising equally cannot escape the measurement discipline that "scores must be probabilities."

---

## Practice Problems

**Problem 12.5.1 — Diagnosing Systematic Underestimation with PCOC** 🟢 Easy

On an ad segment, the model's predicted mean pCTR is 0.020; 1 million impressions actually produced 26,000 clicks. In the same auction there is a competing CPM-billed ad with a bid of 45 yuan.
(a) Compute PCOC (predicted CTR ÷ posterior CTR), and determine the direction and magnitude of the bias.
(b) Assume one CPC ad has predicted and true CTR equal to the segment’s predicted and observed means respectively. It bids 2 yuan per click. Compute both eCPMs and compare them to 45 yuan. Would the segment means alone determine each ad’s outcome?

<details>
<summary>Show solution</summary>

**Approach:** PCOC = predicted mean ÷ posterior mean; then compute eCPMs with the predicted and true pCTR respectively to compare auction outcomes.

- (a) Posterior CTR = 26,000 / 1,000,000 = 0.026. PCOC = 0.020 / 0.026 ≈ **0.77**; the model systematically **underestimates by about 23%**.
- (b) The CPC ad's true eCPM = $0.026 \times 2.0 \times 1000 = 52$ yuan; the model's predicted eCPM = $0.020 \times 2.0 \times 1000 = 40$ yuan $< 45$, so it **loses** the auction. But by the true value 52 > 45, it **should have won** — the underestimation cost the platform an impression with higher expected revenue.

The means alone are insufficient. Two equally exposed ads with rates 0.010 → 0.013 and 0.030 → 0.039 have the same segment means. The first yields 20 and 26 yuan per thousand, losing both times.

**Key points:**
- The direction of PCOC's deviation from 1 directly indicates over- or underestimation; it is the most common online calibration guardrail metric.
- Calibration bias changes not just "the number reported" but auction outcomes and platform revenue — this is the first link of the consequence chain in 12.5.0.

</details>

---

**Problem 12.5.2 — Examination Decomposition and Debiased Ranking** 🟡 Medium

The probabilities of being seen at positions 1 and 2 are $P(\text{seen}) = 0.90$ and $0.60$ respectively. The logs show: ad A's observed CTR at position 1 is 4.5%, ad B's at position 2 is 2.4%.
(a) Compute the two ads' $P(\text{relevant} \mid \text{user, ad})$ under the examination hypothesis.
(b) If you rank directly by observed CTR, by how many times is A's advantage overestimated? What does this mean for bid conversion?

<details>
<summary>Show solution</summary>

**Approach:** Observed CTR = $P(\text{seen}) \times P(\text{relevant})$; dividing recovers the debiased relevance.

- (a) A: $4.5\% / 0.90 = 5\%$; B: $2.4\% / 0.60 = 4\%$.
- (b) Observed order: A/B = $4.5/2.4 = 1.875$ times; the debiased true quality ratio = $5/4 = 1.25$ times. Ranking directly by observed CTR overestimates A's advantage by about $1.875/1.25 = 1.5$ times — the position dividend is booked as ad quality. In bid conversion (eCPM = pCTR × bid × 1000), this is equivalent to systematically overestimating high-position ads and underestimating low-position ones; every revenue forecast after swapping slots is distorted.

**Key points:**
- The examination decomposition is the minimal tool for a "debiased A/B comparison": dividing by position propensity restores comparable quality.
- Position bias hurts not only ranking but all arithmetic that takes pCTR as an input — exactly why 12.5.4 says "debias first, then calibrate."

</details>

---

**Problem 12.5.3 — ESMM's Multiplicative Structure and the Source of Its Gradients** 🟡 Medium

For an impression sample in ESMM, the model outputs: pCTR $= 0.02$, pCTCVR $= 0.001$.
(a) What is this sample's pCVR?
(b) Why doesn't ESMM model it as direct division $\text{pCVR} = \text{pCTCVR} / \text{pCTR}$, instead insisting on the multiplicative structure?
(c) The loss $\mathcal{L} = \sum l_{\text{ctr}} + \sum l_{\text{ctcvr}}$ contains no direct supervision term for CVR. Explain where the CVR tower parameters' gradients come from, and spell out the exact meaning of "implicit learning."

<details>
<summary>Show solution</summary>

**Approach:** Chain rule + partial derivatives of the product.

- (a) $\text{pCVR} = \text{pCTCVR} / \text{pCTR} = 0.001 / 0.02 = 0.05$ (here as an after-the-fact conversion, not a modeling approach).
- (b) Division has two pitfalls: when pCTR is small (clicks are inherently low-probability, e.g., 0.001), the quotient explodes numerically and can exceed 1, violating the probability range; the multiplicative form guarantees $\text{pCTR} \cdot \text{pCVR} \in (0,1)$ and numerical stability.
- (c) $l_{\text{ctcvr}}$ measures the discrepancy between the conversion label $z$ and $\hat{y} \cdot \hat{c}$. For the CVR tower parameters $\theta_{\text{cvr}}$, the gradient $\partial l_{\text{ctcvr}} / \partial \theta_{\text{cvr}} = (\partial l_{\text{ctcvr}} / \partial \hat{y}\hat{c}) \cdot \hat{y} \cdot \partial \hat{c} / \partial \theta_{\text{cvr}}$ backpropagates through the product — **the CVR tower is updated only by $l_{\text{ctcvr}}$**; the CTR tower and the shared embedding are updated by both terms. "Implicit learning" means pCVR has no label or loss of its own, existing only as an intermediate variable driven by the product's residual.

**Key points:**
- Multiplication preserves probability bounds. Joint labels give indirect supervision. Check data coverage where clicks are rare.

</details>

---

**Problem 12.5.4 — Facebook's Negative-Sampling Prior Correction** 🔴 Hard

To speed up training, negatives are downsampled with retention ratio $w = 0.1$ (1 of every 10 negatives kept). A certain ad's model output online is $\hat{p} = 0.05$ (on the training-distribution convention).
(a) Starting from "downsampling changes the positive proportion," derive the prior correction formula $\hat{p}' = \hat{p} / (\hat{p} + (1-\hat{p})/w)$, and compute the corrected probability.
(b) Without correction, in which direction does the estimate err, and by roughly how many times?
(c) Besides the closed-form correction, what other equivalent approaches exist? What are their respective conditions of applicability?

<details>
<summary>Show solution</summary>

**Approach:** Write out the relation between the positive proportion in the downsampled training distribution and the true proportion, then invert.

- (a) Keep all positives and retain each negative independently with probability $w$. For a model calibrated on the sample, $\hat p=q/(q+w(1-q))$. Multiply through to get $\hat p(q+w(1-q))=q$. Thus $q=\hat p/(\hat p+(1-\hat p)/w)=0.05/9.55\approx0.005236$.
- (b) The sample probability is about 9.55 times the true value. The odds scale by exactly $1/w$, since $\hat p/(1-\hat p)=q/[w(1-q)]$. As the true probability rises from 0.9 to 0.99, absolute bias falls from about 0.089 to 0.009. Spend also depends on wins, settlement and pacing.
- (c) With other distortions, try Platt scaling or isotonic regression on representative validation traffic. The closed form assumes known constant retention and pure prior shift.

**Key points:**
- The derivation of the correction formula always starts by writing out "the composition of the training distribution," then inverting for the true distribution.
- This is the quantitative version of Common Mistake #4: negative sampling is no free lunch — the output must be converted back to the online convention.

</details>

---

**🏆 Problem 12.5.5 — Computing ECE by Hand and PAVA Isotonic Calibration**

Given 8 samples (sorted by predicted value):

| Predicted value | 0.1 | 0.2 | 0.3 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| True label | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 1 |

(a) Compute ECE with two buckets $[0, 0.5)$ and $[0.5, 1]$.
(b) Run the PAVA algorithm on all 8 points to fit the isotonic calibration, writing out each merge step and the final calibrated output for each prediction.
(c) Recompute the two-bucket ECE with the calibrated values.
(d) Point out the engineering flaw of "fitting and evaluating on the same data" above, and the risk of PAVA outputting extreme steps such as 0 and 1.

<details>
<summary>Show solution</summary>

**Approach:** ECE weights buckets by size; PAVA repeatedly merges adjacent blocks that violate monotonicity after sorting by prediction.

**(a)** Bucket 1 $[0,0.5)$: conf $= (0.1+0.2+0.3+0.4)/4 = 0.25$, acc $= 0/4 = 0$, $|\text{diff}| = 0.25$. Bucket 2 $[0.5,1]$: conf $= (0.6+0.7+0.8+0.9)/4 = 0.75$, acc $= 3/4 = 0.75$, $|\text{diff}| = 0$.

$$\text{ECE} = \frac{4}{8} \times 0.25 + \frac{4}{8} \times 0 = 0.125$$

**(b)** Initial block-mean sequence (sorted by prediction): $0,\ 0,\ 0,\ 0,\ 1,\ 1,\ 0,\ 1$. Check monotonicity: positions 6→7 show a $1 \to 0$ violation. Merge blocks $\{(0.6,1),(0.7,1),(0.8,0)\}$ with mean $2/3$. New sequence: $0,\ 0,\ 0,\ 0,\ 2/3,\ 2/3,\ 2/3,\ 1$, now monotone; PAVA terminates. Calibrated outputs:

| Original prediction | 0.1 | 0.2 | 0.3 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| Calibrated value | 0 | 0 | 0 | 0 | 2/3 | 2/3 | 2/3 | 1 |

**(c)** Bucket 1: conf $= 0$, acc $= 0$, diff $= 0$. Bucket 2: conf $= (2/3 \times 3 + 1)/4 = 0.75$, acc $= 0.75$, diff $= 0$. $\text{ECE} = 0$ — after calibration, a perfect fit.

**(d)** Two flaws. First, **data leakage**: the calibration curve is fit and evaluated on the same data, so ECE = 0 partly reflects overfitting — in engineering you must fit on an independent validation set and evaluate on a different batch of data. Second, **extreme steps in sparse regions**: PAVA produces hard boundaries like 0 and 1, which are extremely unstable in sample-sparse high/low-score regions (here each bucket has only 4 samples); Alimama's use of smoothing (SIR) and Bayesian priors (Bayes-SIR) is precisely to mitigate this, and small-sample scenarios can also fall back to Platt scaling with fewer parameters.

**Key points:**
- The essence of PAVA: repeatedly merge "adjacent violators" by averaging until the mean sequence is monotone — it is the optimal solution of isotonic regression.
- ECE depends on the bucketing scheme; in engineering, look simultaneously at reliability diagrams (with sample counts overlaid), PCOC, and sliced metrics to avoid being misled by a single number.

</details>
