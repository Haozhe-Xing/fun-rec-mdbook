<div style="display: flex; gap: 12px; margin-bottom: 24px; flex-wrap: wrap; align-items: center;">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~60 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; font-weight: 600; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# Open-Loop and Closed-Loop Advertising

> This chapter requires reading 12.4 (Smart Bidding and Budget Control) first — the oCPM and deep conversion bidding formulas are the foundation for "what closed-loop can do"; as well as 12.5 (Estimation Bias and Calibration) — attribution and delayed feedback are the prerequisite for "why open-loop is hard." This chapter closes out all of Part 12 from the perspective of **data observability**.

The previous five chapters covered four facets of one thing: how to deliver (12.1), how to bill (12.2), how to price (12.3), how to bid (12.4), and how to measure (12.5). But all of these elaborate mechanisms rest on one unstated assumption — **how much conversion data the platform can observe**. Consider the same oCPM bid formula: $\text{eCPM} = 1000 \cdot \text{pCTR} \cdot \text{pCVR} \cdot \text{Bid}_{\text{CPA}}$. In a Douyin store, the user places the order and pays entirely under the platform's nose, and the pCVR model has a flood of conversion labels to learn from every day; yet the moment an advertiser runs an "App download" campaign, the user jumps out of Douyin and taps the download button in the App Store, and Douyin cannot see at all whether that "conversion" actually happened. The same formula: in the first scenario pCVR is real, observed data; in the second scenario pCVR is half guesswork and half waiting.

This chapter discusses the line that splits the advertising world in two: **whether the conversion behavior happens inside the domain the platform can observe**. Inside the domain is **closed-loop advertising (Closed-loop Advertising)**; outside the domain is **open-loop advertising (Open-loop Advertising)**. You will see how this line decides how deep a platform can optimize, how high a price it can quote, and how large a promise it can keep — and how the privacy wave keeps pushing this line toward "the platform's own closed loop."

After reading this chapter, you will be able to:

- Use the criterion "whether the conversion is inside the platform's observable domain" to classify any advertising scenario as closed-loop or open-loop, and explain that what it affects is not the ad format but the data link
- Explain why closed-loop lets the platform train deep pCVR models, do deep conversion bidding (payment/ROI/next-day retention/7-day ROI), and how the "the more you bid, the more accurate" positive loop pushes eCPM higher
- Trace touchpoints, callbacks and MMP deduplication across six credit rules
- Distinguish ATT authorization, SKAN postbacks, cohort statistics and historical Android designs
- Walk through the six-layer open-loop engineering stack — postback protocol (clickid/idempotency/out-of-order), MMP arbitration and anti-fraud, SKAN implementation (conversion-value encoding), modeling under sparse delayed labels (shallow proxy + deep correction), semi-closed-loop incentive design, and incrementality measurement (geo experiments/synthetic control/MMM)
- Use one comparison table to tie together the full differences between closed-loop and open-loop across bidding goals, data availability, delayed feedback, model training, and attribution certainty, and complete the tiered practice problems

---

## 12.6.0 The Second Axis of Advertising: Data Observability

In 12.1's ecosystem panorama, we cut advertising three ways by the "evolution of delivery models": direct sales, ad networks, and programmatic trading. That was an axis about **transaction structure**. Now we introduce a second axis, orthogonal to transaction structure: **data observability (Data Observability)** — whether the conversion the advertiser wants happens inside the platform's line of sight or outside it. Only when the two axes are put together do you get a complete map of advertising: you must know how traffic is bought (12.1), and also how conversions are seen (this chapter).

The two ends of this axis have industry-standard names. **Closed-loop advertising (Closed-loop Advertising)**, also called the **inner loop**: the entire chain of impression, click, order, and payment happens inside the platform's own ecosystem, and no data ever leaves the platform. Typical forms are the e-commerce closed loops of Douyin Store and Kuaishou Store, or the on-platform purchase inside Facebook Shops — the user sees the ad in the feed, taps in, lands directly on the product page, and orders and pays entirely inside the app. **Open-loop advertising (Open-loop Advertising)**, also called the **outer loop**: the conversion happens outside the platform; the user sets out from the ad click, jumps out of the platform to download from the App Store, to register on a brand's official site, or to purchase in an offline store. The platform's line of sight breaks here — it can confirm "the user clicked the ad," but cannot confirm "whether the user actually downloaded or bought."

There is one understanding that must be nailed down first: **open-loop vs closed-loop is not a difference of ad format, but a difference of whether the data link is closed**. Native ads, feed ads, and other "formats" do not naturally belong to either end — the same feed ad, when promoting a "Douyin Store product," is closed-loop; when promoting "an App download of some mobile game," is open-loop. There is only one criterion: when the user completes the conversion, can the platform observe it directly? The power of this criterion is that it is a binary switch: when the link is closed, every layer of conversion further down the funnel (order, payment, repeat purchase, next-day retention) is training data for the platform; when the link is broken, the platform is left with only "click" as the single relatively reliable signal, and everything beyond it depends on whether the advertiser is willing and able to post back.

![Open-loop vs closed-loop comparison: left is closed-loop, with impression→click→order→payment all inside the platform box and data flowing back to the platform; right is open-loop, with conversion jumping out to App Store/official site/offline, and the postback dashed line broken](../images/part12-loop-comparison.svg)

In the left closed-loop chain, all four steps are enclosed in the "platform domain" box, conversion data flows back immediately along solid arrows, and both the model and the bidding get complete labels. In the right open-loop chain, "impression→click" is still inside the platform, but the "conversion" step jumps out of the box, pointing to the App Store, the brand's official site, or an offline store — between the platform and the conversion there is only a dashed line that requires the advertiser's postback, and that line can break at any moment.

### Who Holds the Ledger

> Closed-loop advertising is like running the cash register in your own store: every transaction is recorded in your own ledger — what sold today, who bought it, and what they bought next — just flip the ledger to find out. Open-loop advertising is like settling the bill in someone else's store: you can only watch the customer walk in (the click); whether they bought anything inside, and how much, you have to rely on the shop owner texting you afterward (the postback). Whoever holds the ledger decides how smartly you can restock the next day.

This section establishes the criterion for this chapter. The next four sections unfold along the two ends of this axis. 12.6.0 establishes the criterion; 12.6.1 explains why closed-loop is "the better end"; 12.6.2 and 12.6.3 cover the two classic headaches of the open-loop end — attribution and privacy; 12.6.4 lays the technical differences of the two ends into one panoramic table; 12.6.5 is the engineer-facing six-layer open-loop practice; 12.6.6 returns to the overall closing of Part 12.

---

## 12.6.1 What can we learn from recorded payments?

An ad gets 100 clicks. By midnight the platform has recorded eight payments. Two more readers put away their phones and order the following day. Labelling all 92 remaining clicks as “no purchase” at midnight would give at least two incorrect labels.

In a closed loop, the same platform records the click and payment. That makes matching easier, though refunds, delays and device changes can still matter. In an open loop, a customer may pay in the merchant’s app. If the merchant reports the payment time and a matching ID, the platform can still learn from purchases. A missing report leaves the outcome unknown.

Before estimating the probability of purchase after a click (pCVR), set an observation period. On the same clicks the first day gives 8%. Counting the two later orders gives 10%. Compare models over equal observation periods.

**One more question.** Does matching ten payments to clicks mean that advertising brought in ten extra orders? Some customers might have bought anyway. To measure the additional effect you need a comparable control group.

## 12.6.2 The Attribution Problem of Open-Loop

Now turn the lens to the open-loop end. The conversion happens outside the domain and the platform cannot see it, so the question standing between the advertiser and the platform is: **which ad deserves credit for this conversion?** This is **attribution (Attribution)** — in the advertising behavior chain, identifying which ad, which channel, brought about the "key behavior." In closed-loop scenarios this problem barely exists (the conversion happens inside the platform, and the link is unique); in open-loop scenarios it becomes a problem that must be solved with infrastructure.

Where linking is permitted, the publisher assigns a click ID. On purchase the advertiser sends an event ID, time and any permitted click ID through an SDK or API. The receiver deduplicates events, checks the attribution window and assigns credit. The resulting statistics can guide spending. Leave orders without a permitted key unmatched. Cohort estimates cannot establish individual links.

After getting "who converted at which step," one must still decide "how to split the credit" — this is the **attribution model (Attribution Model)**. Note its essence: attribution is not the measurement of objective fact, but a convention of **allocation rules**. For the same user journey, switch the model and the conclusion can be diametrically opposite. The common attribution-model spectrum is shown in the following table:

| Model | Credit allocation rule | Applicable scenario |
|------|-------------|---------|
| Last-click | 100% to the last click before conversion | Simple and direct; mobile default |
| First-touch | 100% to the first touchpoint | Measures top-of-funnel discovery/awareness |
| Linear | Split evenly across all touchpoints | Treats every interaction as equally valuable |
| Time-decay | Touchpoints closer to conversion get more | Short-cycle intent-driven |
| Position-based | More to the first and last touchpoints, less to the middle (U-shaped) | Balances discovery and closing |
| Data-driven | Algorithm assigns credit automatically from observed contributions | High volume, multi-channel |

![Attribution model spectrum: the same multi-touchpoint path receives completely different credit allocations under five models](../images/part12-attribution-models.svg)

A shopper sees ad A, clicks B, then clicks C and places an order. **A is the first touchpoint, B gets the first click and C gets the last click.** If impressions count as touchpoints, first-touch attribution credits A with the entire order. Last-click attribution credits C.

<iframe title="Allocate one conversion across touchpoints under different rules" src="../viz/part12-attribution.html?embed&vizId=part12-attribution" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

Switch models and watch B’s share. It receives one third under a linear rule, but just one fifth under a 40/20/40 split. With time decay, its share also depends on how long before the purchase the click occurred. Each time, the total is one order.

Attribution also has a question of "who does the counting." **Self-attribution**: the platform or media completes the attribution itself and claims "this install was brought by me" — Apple Search Ads and some leading platforms take this approach. **Non-self-attribution**: the advertiser matches users to media information itself and completes attribution independently. The problem is that if every ad network "claims its own win," then when multiple networks run in parallel, the sum of the install counts each network reports far exceeds the true install count — **often reaching 200% to 300% of the true install volume**. So a neutral third-party arbiter enters the stage: the **Mobile Measurement Partner (MMP)**, such as AppsFlyer, Adjust, Branch, Singular, and Kochava. The MMP stands between the advertiser and the various ad networks, deciding with a unified standard which conversion each one should be credited for, and pressing down the "every vendor praises its own melons" double counting.

### Judge vs Litigant

> The attribution model is the rule of "how to adjudicate" (last-click = trust only the final blow; linear = everyone gets a share), while the MMP is the institutional arrangement of "who plays judge." Letting an ad network attribute its own conversions is like letting the litigant write its own verdict — each one believes itself to be the key contributor to the conversion, so the sum naturally exceeds 100%. The value of the MMP is to move the adjudication right from the litigant's hands to a neutral third party.

> Suppose the platform logs clicks only. The earliest recorded event is now B. The same rule applied to different logs can change the answer. Before comparing channels, check which events they record and how far back each looks.

---

## 12.6.3 The Privacy Wave Makes Open-Loop Harder

On iOS 14.5 and later, tracking across companies and access to the advertising identifier (IDFA) are subject to Apple’s ATT permission requirements. Apple prohibits deriving a unique device identifier from IP addresses, browser configuration or other device data. Tracking permission does not authorize fingerprinting.

**SKAdNetwork (SKAN)** lets the device send privacy-limited install-validation postbacks to ad networks. The advertised app’s developer may configure a copy of winning postbacks. An individual postback omits direct user identifiers. The recipient can subsequently aggregate records by campaign.

![SKAN 4 observes conversions in three windows. After closure or locking and a random delay, the device sends postbacks to the ad network and optional winning copies to the developer.](../images/part12-skan-privacy-attribution.svg)

Count days from first launch. Consider three cases.

- Tier 0 sends only the first winning postback, with a two-digit source identifier and no conversion value.
- In eligible higher tiers the winning network can receive up to three postbacks. For example, record first purchase in window one, day-three retention in window two and later spending bands in window three. Count the install once.
- Without a configured copy, the network still receives postbacks and the developer endpoint receives zero copies.

**Historical Android example (December 2026).** Google lists Android Privacy Sandbox’s Attribution Reporting and Topics APIs as deprecated and scheduled for removal. The former offered event-level and noisy aggregate reports. The latter supplied interest topics. Compare their privacy and granularity tradeoffs as historical designs. Verify platform support separately for new systems.

Report authorized matches, postback aggregates and uncertainty intervals for unmatched outcomes separately. Sources can overlap, so define a deduplication rule before combining them.

---

## 12.6.4 The Full Technical Difference Between Closed-Loop and Open-Loop

Gather the differences of the previous three sections into one table, and the divide between closed-loop and open-loop is no longer an abstract concept but a string of technical differences that can be checked item by item.

| Dimension | Closed-loop advertising (inner-loop) | Open-loop advertising (outer-loop) |
|------|------------------|------------------|
| Bidding goal | Deep: payment/ROI/next-day retention/7-day ROI | Shallow: click/activation/form/registration |
| Data availability | Full link inside the platform domain, directly observed | Conversion outside the domain, depends on advertiser postback |
| Delayed-feedback severity | Low: instant platform visibility, controllable label window | High: postback delay + SKAN random delay, labels arrive late |
| Model training | Directly trains deep pCVR / pDeepCVR | Relies on sparse postback labels, mostly shallow models |
| Attribution evidence | Permitted links between first-party events | Authorized callbacks, privacy reports and cohort estimates |

This table is not an isolated checklist; it collects, one by one, the foreshadowing planted in earlier chapters. The **bidding goal** column corresponds to the oCPM deep conversion bidding of 12.4.1 — only closed-loop qualifies to do back-funnel objectives such as "payment/ROI," while open-loop can only stop at "activation/form." The **delayed-feedback severity** column corresponds to the delayed feedback and label window of 12.5.3: in closed-loop, conversions are instantly visible and the label window is easy to set; in open-loop, conversions must wait for both the advertiser's postback and SKAN's random delay, so the time for labels to mature is stretched and uncontrollable — the risk of "calibrating before labels mature" is multiplied in open-loop. The **model training** and **attribution certainty** columns correspond to the sample-selection bias of 12.5.2 and the winner bias of 12.5.3: the conversion labels an open-loop model can get are sparse and biased, and the crack between the training space and the inference space is far wider than in closed-loop.

![Bidding-goal spectrum ladder: from shallow impression/click/activation/form, across the dividing line to deep payment/ROI/next-day retention/7-day ROI](../images/part12-bidding-goals.svg)

The left half of the ladder holds the shallow goals that open-loop can also do — impression, click, activation, form, registration — where the platform needs only to observe front-funnel behavior to bid; crossing the "deep goals only closed-loop can do" dividing line are payment, ROI, next-day retention, and 7-day ROI, deep objectives that require seeing back-funnel conversions. The ladder climbs step by step, corresponding to the platform's observation requirement on conversion data deepening step by step — this is the visual expression of "data observability decides optimization depth."

Here is an engineering detail that is easy to overlook: the threshold for deep goals is not just "being able to observe," but "whether the observation is dense enough." Back-funnel events such as payment and next-day retention are naturally sparse and high-latency, and oCPX-type products usually require cumulative conversion counts to reach a threshold before deep goals can be enabled — this is also the recurrence of 12.4.1's two-phase cold-start thinking on back-funnel objectives. Closed-loop only makes "accumulating enough data" feasible and fast; it cannot make sparse events dense.

---

## 12.6.5 Open-Loop Engineering in Practice: Wiring the Broken Link Back, Engineering-Style

The previous sections characterized the open-loop predicament at the conceptual and mechanism level. This section switches perspective: suppose you are the engineer at an open-loop advertising platform — the link is already broken, so **how do you build the infrastructure to wire it back as much as possible**? This engineering stack has six layers, bottom to top: the postback protocol, MMP arbitration, privacy-framework implementation, modeling under sparse labels, the semi-closed-loop compromise, and, at the top, incrementality measurement.

### Layer 1: Postback Protocol and Touchpoint-Identifier Engineering

Record the ad, creative, campaign, time and a click ID where permitted. A conversion includes an event ID, type, event time and any required amount. A web-to-app transition can lose the click ID, so some events will remain unlinked.

Real-time callbacks support bidding and batches help reconcile accounts. Deduplicate by advertiser, event type and event ID. Within a permitted event stream, reorder by event time. Payment can arrive before activation even if it happened later.

### Layer 2: The MMP's Arbitration Mechanism and Anti-Fraud

An MMP applies consistent rules across permitted channel data. With a seven-day click window and a one-day view window, a click two days earlier and a same-day view may both qualify. Apply the chosen credit rule. Keep installs without evidence unattributed. Some may be organic.

![The measurement partner matches publisher touchpoints to a reported conversion, then applies one attribution rule.](../images/part12-open-loop-mmp-arbitration.svg)

A user clicks on channel A on Monday and channel B on Wednesday, then installs on Thursday. Both clicks fall inside a seven-day window. A last-click rule gives B one install and A zero. The measurement partner needs both logs to avoid counting that single install twice.

To spot duplicate callbacks, click injection and false claims, deduplicate event IDs, examine click density and click-to-install times, and reconcile channel totals. Investigate anomalies before drawing conclusions.

### Layer 3: SKAN Implementation Engineering

Validate signatures, distinguish winning from nonwinning postbacks and group by window index. A copy adds no install. Interpret SKAN 4 winning postbacks as follows.

| Days observed | Random delay after closing or locking | Possible conversion value |
|---|---|---|
| 0–2 | 24–48 hours | Fine 0–63 in tiers 2–3, coarse in tier 1, none in tier 0 |
| 3–7 | 24–144 hours | Coarse (low, medium, high) in tiers 1–3 |
| 8–35 | 24–144 hours | Coarse in tiers 1–3 |

For example, one bit of the first fine value might indicate a first purchase. Locking forfeits later updates in that window. The ad network and developer agree on the meaning of up to four source digits. The first winning postback may show two to four digits, later ones only two. Check selection bias before using opt-in samples to calibrate cohort estimates.

### Layer 4: Open-Loop Modeling Under Sparse, Delayed Labels

The model engineer's real situation in open-loop is: **labels are sparse, delayed, and biased**. The three difficulties each have their countermeasures.

**Delayed feedback**: payment/deep conversions happen days or even weeks after the click; waiting for labels to mature leaves the model forever lagging, while using them immediately mislabels "not yet converted" as "negative." There are three mainstream families of solutions — importance sampling (Zhang et al., CIKM 2016, treating "whether the label has matured" as a sampling mechanism and reweighting early observations), multi-task "fake-negative correction" (Chen et al., 2020, modeling the two processes of "will eventually convert" and "conversion already observed" separately), and data duplication/correction in streaming settings (real-time FTRL update frameworks under delayed feedback). The key selection criterion is the **shape of the delay distribution**: e-commerce orders are minute-scale, activation is same-day, payment/next-day retention is multi-day — the longer the delay, the less viable wait-based schemes become.

**Sample selection bias**: an open-loop model's training data contains samples only from "advertisers who post back conversions," while at inference time it must serve all ads; moreover, the willingness to post back correlates with advertiser quality (those with good results are more willing to post back), so the direction of the bias is hard to know a priori. ESMM-style multi-task structures (12.5.2) mitigate the bias in the "click → conversion" segment, but the "whether they post back" segment requires modeling the postback behavior itself (propensity-score weighting) or simply transferring via an on-platform shallow goal as a proxy.

**Label noise**: MMP mis-attribution, attribution-window switches, and channel credit-grabbing all make the conversion labels themselves noisy. The engineering floor is monitoring **attribution-caliber stability** (same-caliber daily conversion counts should not jump without cause) and using a robust loss (e.g., Huber) on the model side to reduce the influence of individual wrong labels.

Connecting this layer back to 12.4: under open-loop, the platform's "deep conversion bidding" is really a **shallow-proxy + deep-correction** structure — the bid formula still uses pCTR × pCVR (shallow, label-abundant), and the postback deep data is then used to periodically calibrate the mapping between the shallow goal and the true deep goal ("at what activation cost does the payment cost most likely meet target"). This is the true form of the "payment bidding" product an open-loop platform can offer: not directly estimating payment, but approximating it through a proxy chain.

### Layer 5: The Semi-Closed-Loop Compromise and Its Optimization Space

The semi-closed-loop (advertiser posts back only some events) is the mainstream state of App download ads today, and its **optimization space** deserves its own treatment. Suppose the advertiser posts back "activation" but not "payment." The platform can directly optimize activation cost, but the correlation between activation cost and payment cost varies by advertiser — at the same activation cost, the users creative A attracts may pay at twice the rate of creative B's. The platform has three levers: **stratified payment-rate estimation by creative/audience dimension** (using the subsample of postback activations whose subsequent behavior is visible — if the platform can observe part of the back funnel through other products — to estimate "which kind of activation is more likely to pay"), **exploratory scaling and the bandit tradeoff** (for targeting combinations with uncertain payment signal, use E&E to decide whether to keep harvesting or explore), and **incentivized postback** (unlocking bidding depth for advertisers who post back in full — payment bidding only opens once payment events are posted back; this is the platform's "trading product capability for data" mechanism design). The last point turns the semi-closed-loop from a purely technical problem into a mechanism-design problem: **data postback itself can be priced and traded**, bordering the data-trading perspective of 12.10.

### Layer 6: Incrementality Measurement: The End of Attribution Is "Did It Even Help"

Attribution answers "who gets the credit"; incrementality measurement answers the more fundamental question: **if these ad budgets were not spent, would the conversions have happened anyway?** In open-loop scenarios, where the attribution chain is already full of holes, the standing of incrementality measurement rises instead. Three tiers of methods: **the experimental method** (geo experiments / audience holdout — split traffic by geography or audience, with the control group receiving no ads at all, and directly measure incremental conversions; causally the cleanest, at the cost of sacrificing control-group revenue); **synthetic control** (use similar unexposed geographies/periods to synthesize a "counterfactual baseline" and estimate the increment during the delivery period); and **marketing mix modeling (MMM)** (decompose sales volume into channel inputs via macro time-series regression, requiring no user-level data — hence its revival in the privacy era). Engineering-wise, the incrementality conclusions must be wired back into delivery: the **channel/creative-level incrementality coefficients** obtained from measurement can correct the "phantom credit" of the attribution caliber and guide budget reallocation across channels — exactly the division of labor of "attribution for accounting, incrementality for decisions."

![Two equal randomized groups record 120 conversions with the campaign and 80 without it. Estimated lift is 40, while attribution credits 60.](../images/part12-incrementality-experiment.svg)

With equally sized randomized groups, the estimated lift is **120 − 80 = 40 conversions**. The attribution rule credits the campaign with 60. The difference of 20 is a gap between two counts. The experiment cannot identify which individual customers would have purchased anyway. With unequal groups, compare conversion rates before scaling the difference to the treated population.

> Stringing the six layers together, the engineering philosophy of open-loop advertising is **engineering approximation in a world lacking certainty**: the postback protocol solves "can we get the data," the MMP solves "is the data we got trustworthy," SKAN modeling solves "how to restore signal from aggregate noise," delayed/bias modeling solves "how to use incomplete labels," the semi-closed-loop mechanism solves "how to incentivize the data to become more complete," and incrementality measurement solves "what decision does this whole ledger actually point to." No layer is a perfect solution, but stacked together, an open-loop platform can support a complete delivery loop at 70%–80% precision — and the core competence of an open-loop advertising engineer is knowing the precision boundary and failure mode of each layer.

### The Archaeology Team

> Closed-loop advertising is like a museum under surveillance: every exhibit's full provenance is on camera. Open-loop advertising is like an excavation site: the artifacts (conversions) are scattered in the soil outside the domain — you first need an excavation protocol (the postback spec), then a neutral appraiser (the MMP) to stop everyone from claiming they dug it up, plus carbon dating (SKAN modeling) to date things from aggregate fragments, probabilistic models (delayed-feedback modeling) to infer the missing parts, and incentive mechanisms (the semi-closed-loop) to make collectors willing to hand over their private holdings. The archaeology team will never get the surveillance footage, but a fully equipped team can reconstruct history well enough to guide today's decisions.

---

## 12.6.6 The Final Closing of Part 12: Closed-Loop Is Not the Goal, Observability Is

Returning to the sentence at the beginning of this chapter, we can now say it in full. The reason closed-loop advertising "changes everything" is not that the word "closed-loop" itself has magic, but that it means **observability (Observability)**: whoever can get more complete conversion data can optimize more deeply. Closed-loop is only one way to achieve observability — pulling conversions into one's own domain. In open-loop scenarios, advertisers can also partially rebuild this observability with high-quality postbacks, the neutral arbitration of MMPs, and a first-party data strategy. So do not chase "closed-loop" as the goal; what you should chase is the thing behind it: **the completeness of the data link**.

Thus we can write down the final multiplicative summary for all of Part 12, adding the last term onto the 12.5 version:

$$\text{Advertising system} = \text{Mechanism design (12.3)} \times \text{Bidding strategy (12.4)} \times \text{Measurement system (12.5)} \times \text{Data observability (this chapter)}$$

Mechanism decides "how the rules are set," bidding decides "how the prediction is spent," measurement decides "whether the prediction is accurate," and data observability decides "whether the prediction has anything to learn from." All the ingenuity of the first three rests on one deeper premise — how many real conversion samples the platform holds. 12.1's ecosystem panorama explained "how traffic flows," 8.3's EGA explained "how the mechanism is learned into the model," and this chapter adds the base they both depend on: without observable conversions, EGM, oCPM, and ESMM are all just doing arithmetic on an incomplete ledger.

The final trend judgment lands on three parallel migrations. First, **super-app closed-loop-ization**: Douyin, Kuaishou, and Taobao pull transactions, livestreaming, and local services into their ecosystems, digging the dual moat of "traffic + observation" ever deeper. Second, the **semi-closed-loop** compromise: the advertiser does not post back everything, only some events (e.g., posting back "activation" but not "payment"), and the platform gets an incomplete label set for partial optimization — this is the gray zone between open-loop and closed-loop, and also the true state of most App download ads today. Third, **privacy policy pushes the first-party data strategy**: as cross-app tracking is institutionally tightened, enterprises and platforms both turn to operating the data relationship they have directly with users. The three migrations point to the same conclusion: **the decisive battleground of future advertising competition is shifting from "who can buy traffic" to "who can see conversions"** — and once you see this line, you have read the last page of Part 12.

---

## Common mistakes in 12.6

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Thinking open-loop/closed-loop is an ad format rather than a data link | "Native ads are closed-loop ads" | The same feed native ad: promoting an on-platform store is closed-loop, promoting an App download is open-loop; the only criterion is "whether the conversion is inside the platform's observable domain" | Use the switch of "where the conversion happens" to judge, not the ad format |
| 2 | Treating attribution as objective fact rather than an allocation rule | "Data-driven attribution computed the true credit" | The attribution model is a convention of "how to split credit"; switch the model and the same journey yields a diametrically different conclusion — there is no single "truth" | Choose the attribution model as a business assumption; ask about chain length and data volume first, then choose the allocation rule |
| 3 | Ignoring postback pollution and attribution fraud | "Trust whatever the advertiser posts back" | Under self-attribution, double counting across networks can reach 200%–300% of the true volume; the postback itself can be faked and polluted | Bring in an MMP for neutral arbitration, unify the standard, and verify postback authenticity |
| 4 | Looking for a person in SKAN | Inferring identity | Fields are limited and delayed | Aggregate by window |
| 5 | Applying closed-loop deep bidding directly to open-loop scenarios | "App download ads directly enable payment ROI bidding" | Payment is outside the domain; the platform cannot see it and cannot receive enough postbacks, so pDeepCVR has nothing to train on | Open-loop should first use shallow goals (activation/form); deep goals require continuous advertiser postback + a data-accumulation threshold |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Data observability | Open-loop vs closed-loop = whether conversion happens inside the platform's observable domain; a data-link difference, not an ad-format difference | The second axis of the advertising world; decides how deep the platform can optimize |
| The value of closed-loop | Directly observe conversions → deep pCVR models → deep conversion bidding (payment/ROI/next-day retention/7-day ROI) → the "the more you bid, the more accurate" flywheel | Industry figures show eCPM generally about 20% higher; the underlying logic of the super-app moat |
| Open-loop attribution | Link, deduplicate and assign credit where permitted | Report unmatched events separately |
| The value of MMP | Neutral third-party arbitration, countering self-attribution double counting | With multiple networks in parallel, reported install counts often reach 200%–300% of the true volume |
| Privacy | ATT governs permission, SKAN 4 has up to three windows | Android Attribution Reporting and Topics are deprecated and scheduled for removal |
| Open-loop engineering, six layers | Postback protocol (clickid/idempotency/out-of-order) → MMP arbitration and anti-fraud → SKAN implementation (conversion-value encoding) → sparse delayed-label modeling (shallow proxy + deep correction) → semi-closed-loop incentivized postback → incrementality measurement | Wire the broken link back layer by layer, engineering-style; 70%–80% precision supports a complete delivery loop |
| Part 12 closing | Advertising system = Mechanism (12.3) × Bidding (12.4) × Measurement (12.5) × Data observability (this chapter) | The decisive battleground shifts from "who can buy traffic" to "who can see conversions" |

### Common questions

**Q1: Is closed-loop advertising necessarily better than open-loop advertising?**
> A: For the platform, closed-loop usually has higher data completeness and optimization depth, but it has a cost: when the advertiser pulls conversions into the platform, it also hands the transaction data and customer relationships to the platform, and its private-domain control declines. For the advertiser, open-loop preserves freedom and first-party data, at the cost of lower measurement precision and no deep optimization. So "closed-loop vs open-loop" is not an absolute good-vs-bad, but a trade-off between data sovereignty and optimization depth — semi-closed-loop (posting back only some events) is exactly the compromise point on this trade-off line.

**Q2: Which attribution model is best? Is data-driven attribution always optimal?**
> Last-click attribution identifies the click closest to purchase. First-touch attribution identifies the first recorded contact, provided the relevant impressions were logged. A data-driven model also depends on what was recorded. Even a large collection of touchpoints cannot by itself tell us how many orders we would lose by withdrawing the ad.

**Q3. Can day-three retention go in the first window?**
> It belongs to days 3–7 in the second window and may use a coarse value. Tier 0 sends no second postback. Missing data cannot establish churn.

**Q4: For delayed-feedback modeling in open-loop, how should the three solution families (importance sampling / fake negatives / streaming FTRL) be chosen?**
> A: Small data volume with tolerance for periodic retraining → importance sampling — model the delay distribution offline and reweight; simplest to implement. Online real-time training (data arriving as a time stream, samples learned as they arrive) → fake-negative correction — treat a conversion as negative until its postback arrives, then correct it, combined with FTRL updates. In between, a "delay window + periodic backfill" compromise works. The shared premise is that samples must be organized by event time (see Problem 12.6.5); otherwise all three families are correcting the wrong bias.

### Connections to Other Chapters

- **12.1** (Computational advertising panorama and ecosystem) — this chapter introduces "data observability," the second axis orthogonal to "transaction structure"; 12.1 covers how traffic flows, this chapter covers how conversions are seen, and the two form the complete advertising map.
- **12.4** (Smart bidding and budget control) — closed-loop can do the deepest layer of the bidding stack (oCPM/deep conversion bidding) precisely because it supplies the training-data premise for pCVR in the 12.4.1 formula; the two-phase cold start recurs on deep objectives.
- **12.5** (Estimation bias and calibration) — open-loop's delayed feedback (postback + SKAN random delay) amplifies 12.5.3's late-label problem; open-loop's sparse postback labels also deepen the 12.5.2 training/inference-space crack.
- **8.3** (End-to-end generative advertising, EGA) — EGA learns allocation and payment end to end into the model, but it still cannot escape the base of "whether there are conversion labels to learn"; without observable conversions, EGA learns only arithmetic on an incomplete ledger.
- **Part 3** (Ranking and estimation models) — the pCVR/pDeepCVR model structures share the same origin, but their "can they be trained" is decided by this chapter's data observability; before a recommendation model enters the advertising scene, first ask whether the data link is closed.

---

## Practice Problems

**Problem 12.6.1 — Classify Closed-Loop or Open-Loop** 🟢 Easy

Classify each of the following scenarios as closed-loop, open-loop, or semi-closed-loop advertising, and state your reasoning (look at "whether the conversion happens inside the platform's observable domain," not the ad format):
(a) A Douyin feed ad for a Douyin Store product, where the user clicks and places the order and pays on-platform.
(b) The same Douyin feed ad, but the landing directs the user to download a mobile game from the App Store.
(c) The game advertiser only posts back the "activation" event, not the "payment" event.
(d) A brand ad in the Facebook feed, where clicking jumps to the brand's official website to complete registration.

<details>
<summary>Show solution</summary>

**Approach:** Judge item by item using the switch of "where the conversion happens + how much the platform can see."

- (a) **Closed-loop**: order and payment both happen on Douyin (Douyin Store), and the platform directly observes the full-link conversion.
- (b) **Open-loop**: the conversion (download) happens in the App Store, outside the platform domain; Douyin cannot see the download event.
- (c) **Semi-closed-loop**: the conversion is still outside the domain, but the advertiser posts back some events (activation), and the platform gets an incomplete label set for partial optimization — the gray zone between open-loop and closed-loop.
- (d) **Open-loop**: the conversion (registration) happens on the brand's official website; Facebook can only confirm the click, and the registration event requires the advertiser's postback or MMP attribution.

**Key points:**
- There is only one criterion: whether the conversion is inside the platform's observable domain — independent of the ad format (feed, native).
- Semi-closed-loop = outside-domain conversion + partial postback, the norm for today's App download ads.

</details>

---

**Problem 12.6.2 — Hand-Computing Attribution Model Allocation** 🟡 Medium

A user journey contains three touchpoints in time order: Ad A impression (day 0) → Ad B click (day 1) → Ad C click (day 3) → conversion order on day 4.
(a) Using the **last-click** and **first-touch** models separately, write out the credit allocation for A, B, and C.
(b) Using the **linear** model, write out the allocation.
(c) Using **position-based** (U-shaped: first and last 40% each, middle split evenly), write out the allocation.

<details>
<summary>Show solution</summary>

**Approach:** Map each model's allocation rule onto the three touchpoints one by one.

- (a) Last-click: the last click before conversion is **C**, so A = 0%, B = 0%, **C = 100%**. First-touch: the first touchpoint is **A**, so **A = 100%**, B = 0%, C = 0%.
- (b) Linear: split three ways, **A = B = C = 1/3 ≈ 33.3%**.
- (c) Position-based (U-shaped): first touchpoint A = 40%, last touchpoint C = 40%, middle B = 20%, summing to 100%.

**Key points:**
- B receives nothing under the first two rules, a third under the linear rule and a fifth under the position-based rule. None of these numbers tells us what would happen if we removed ad B.
- Last-click and first-touch are "all-or-nothing" extreme rules; linear and position-based are "smooth allocation" rules.

</details>

---

**Problem 12.6.3 — Time-Decay Attribution Weights** 🟡 Medium

Same journey as 12.6.2 (A impression day 0 → B click day 1 → C click day 3 → conversion day 4). The time-decay model allocates by "the closer to conversion, the larger the weight"; suppose each step back halves the weight: C's base weight is 1, B's is 1/2, A's is 1/4.
(a) Compute the normalized credit percentages for A, B, and C.
(b) Compared with the linear model, explain why time-decay is more reasonable in a "short-cycle intent-driven" scenario.
(c) If B and C are two clicks on the same day (B day 3, C day 3), how should the time-decay weights be adjusted? What limitation does this expose in the model?

<details>
<summary>Show solution</summary>

**Approach:** Assign weights by the rule, then normalize to percentages; then discuss time information and the model's limitation.

- (a) Weight sum $= 1 + \frac12 + \frac14 = 1.75$. Normalized: C $= 1/1.75 \approx \mathbf{57.1\%}$, B $= 0.5/1.75 \approx \mathbf{28.6\%}$, A $= 0.25/1.75 \approx \mathbf{14.3\%}$.
- (b) The linear model ignores time, treating "the day-0 impression" and "the day-3 click, one day before conversion" equally. Under short-cycle intent-driven (e.g., "want to buy soon"), the touchpoint near the conversion is the real final push; time-decay tilts credit toward C, better matching the intuition of "closer is more critical."
- (c) If B and C are the same day, they are "equidistant from conversion," and their weights should be equal: C = B = 1, A = 1/2 (if still "halving per step back"). This exposes time-decay's limitation: it is fundamentally "decay by touchpoint order," not "decay by real time interval" — it uses only ordinal information, not the quantified time difference. A more refined implementation should assign weights directly by time difference (e.g., exponential decay $w = \lambda^{T-t}$).

**Key points:**
- Attribution weights are normalized: first assign relative weights, then divide by the sum.
- Time-decay uses "order" rather than "time difference," which is its simplification; when real time information is needed, switch to exponential time decay.

</details>

---

**Problem 12.6.4 — Quantifying SKAN Attribution Collapse** 🔴 Hard

A game has 10,000 installs. Assume 25% have authorized matches and, after deduplication, SKAN covers 60% of the remainder.
(a) Find the three group sizes.
(b) How should unmatched outcomes be reported?
(c) Compare SKAN timing and granularity with IDFA. Can fingerprinting or Android Topics fill identity gaps?

<details>
<summary>Show solution</summary>

**Approach:** Split the three parts by ratio, then map each part to the three-layer hybrid attribution strategy.

- (a) There are 2,500 authorized matches, $7500\times0.6=4500$ additional SKAN-covered installs and 3,000 remaining.
- (b) Report unmatched counts separately, optionally with cohort estimates and uncertainty. The disjoint proportions are assumptions for this exercise.
- (c) SKAN delays limited fields after observation windows and lacks an IDFA-style device key. Apple prohibits fingerprinting for identity. Android Topics supplied interest categories, never individual identities, and is deprecated and scheduled for removal.

</details>

---

**Problem 12.6.5 — Designing Postback Deduplication and Out-of-Order Handling** 🔴 Hard

You are the postback-system engineer at an advertising platform. The advertiser's server asynchronously calls back the platform's conversion API after a successful payment, and production shows three kinds of dirty data: (1) the same payment is called back 3 times due to a retry mechanism; (2) an "activation" postback arrives 2 hours after the corresponding "payment" postback (network retry); (3) one postback's timestamp is mis-stamped 8 days in the past by the advertiser server's wrong clock.
(a) Design the idempotency dedup key: which fields should it take, and why is "order number" alone not enough?
(b) How do you recover the true ordering from the out-of-order event stream? Explain why offline training samples must be organized by true event time, not arrival time.
(c) How do you detect and mitigate the clock error?

<details>
<summary>Show solution</summary>

**Approach:** The three essentials of a postback protocol: the idempotency key, timestamp reordering, and clock verification.

- (a) The idempotency key = device identifier (clickid or a normalized device ID) × event type × business dedup key (e.g., order number). The order number alone is not enough because: different advertisers may use the same order-number format and even duplicate sequence numbers, and the same order may correspond to different event types ("payment succeeded" and "refund") — the event's ownership (which device, which ad's conversion) must be encoded into the key, and the server dedupes with set semantics on the key.
- (b) Reorder by the **event-occurrence timestamp** carried in the postback body (not the arrival time), per (device, event chain). If offline training is organized by arrival time, the delayed "activation" would be sorted after "payment," creating negative-sample leakage and an inverted funnel ("payment before activation"); the model learns the postback system's delay distribution, not user behavior. The correct approach is to wait out a delay window (e.g., 1 hour to 1 day) before backfilling sample labels, or use delayed-feedback modeling (importance sampling / fake-negative correction) to correct the bias.
- (c) Detection: compare against the platform's receive time; flag as anomalous if the deviation exceeds a threshold (e.g., the event timestamp is earlier than the corresponding click time, or later than the receive time). Mitigation: estimate a per-advertiser clock offset using the median difference between receive time and event time; samples outside the confidence interval go to a quarantine zone for manual/rule review rather than directly into the training stream.

**Key points:**
- The idempotency dedup dimensions are "device × event type × business key" — none can be missing.
- Training samples are organized by event time and truncated by arrival time — the difference between the two is exactly the delayed-feedback problem itself.
- Clock verification is the most easily overlooked source of dirty data in a postback protocol.

</details>

---

**🏆 Problem 12.6.6 — Designing a Closed-Loop Deep Conversion Bidding Plan**

You are an algorithm engineer at a super-app advertising platform that has built a complete e-commerce closed loop (on-platform impression→click→order→payment, fully observable). Design a deep conversion bidding plan for an "on-platform store product promotion" advertiser, with the following requirements:
(a) Specify the bidding-goal choice: pick one from "payment-per-order bidding / payment ROI bidding / activation–next-day-retention dual bidding / 7-day ROI bidding," and explain the reasoning and the advertiser profile it suits.
(b) Write out the core formula for deep bidding (extending 12.4's oCPM to a deep objective), and explain the relationship between pDeepCVR and ordinary pCVR.
(c) Give the cold-start and data-accumulation transition plan, and how the "cumulative conversion count threshold" is set.
(d) Discuss this plan's advantages over an "open-loop App download ad" along three dimensions: data, bidding depth, and delayed feedback.

<details>
<summary>Show solution</summary>

**Approach:** Extend 12.4's oCPM bidding stack to closed-loop back-funnel objectives, then constrain the plan with 12.5's delayed feedback and cold-start discipline.

**(a) Choice**: If the advertiser is a merchant oriented toward "long-term payment/LTV," choose **payment ROI bidding** or **7-day ROI bidding** — it directly takes "payment amount per yuan of ad spend" as the optimization target, aligning with the advertiser's ultimate business value. If the advertiser wants both new-customer volume and retention quality, choose **activation–next-day-retention dual bidding** (the platform jointly estimates pCTR, pCVR, and pDeepCVR, balancing shallow cost and deep retention). This problem develops "payment ROI bidding" as the example.

**(b) Core formula**: Deep bidding is the back-funnel extension of the 12.4.1 oCPM formula — substitute the entire "click → payment" deep conversion probability:

$$\text{eCPM} = 1000 \cdot \text{pCTR} \cdot \text{pDeepCVR} \cdot \text{Value}_{\text{per-conversion}}$$

where $\text{pDeepCVR}$ is the deep conversion probability of "click → payment," and $\text{Value}_{\text{per-conversion}}$ is the target value per payment declared by the advertiser (under a payment-ROI goal, the value anchor converted from "target ROI × payment amount"). Its relationship to ordinary pCVR: ordinary pCVR is "click → order," pDeepCVR is "click → payment" or "click → next-day retention" — the latter sits deeper in the conversion funnel, with sparser samples and higher latency, but closer to "money." The value of closed-loop is exactly that the platform can directly observe the deep label "payment," allowing pDeepCVR to be trained directly.

**(c) Cold start and threshold**: Payment events are sparse and high-latency; a new ad has no deep conversion statistics, and pDeepCVR has no confidence in it at all. The transition plan follows the two phases of 12.4.1: first deliver with a shallow goal (such as order bidding or CPC) to accumulate payment samples; once the cumulative payment-conversion count crosses the threshold (e.g., 30–50 payment conversions, set by the platform's confidence policy), switch to payment ROI bidding. The point of the threshold is to guarantee that the pDeepCVR model has a minimum usable statistical confidence for this batch of ads — switching too early is like the platform betting blind on the back funnel.

**(d) Advantages over open-loop**: **Data** — closed-loop directly observes payment, while open-loop depends on advertiser postback, which is sparse under privacy restrictions; **bidding depth** — closed-loop can do back-funnel objectives such as payment/ROI/next-day retention/7-day ROI, while open-loop can only stop at activation/form; **delayed feedback** — closed-loop payment is instantly visible with a controllable label window, while open-loop must wait for postback + SKAN random delay, stretching the label-maturity time and making it uncontrollable. The three together are exactly why the 12.6.1 "the more you bid, the more accurate" flywheel can spin.

**Key points:**
- Deep bidding = the oCPM bidding stack extended to back-funnel objectives (payment/ROI/retention), and the core is whether the platform can directly observe pDeepCVR's labels.
- Closed-loop does not "unlock deep goals for free"; it only makes "accumulating enough deep data" feasible; sparse events still require cold start and threshold constraints.

</details>
