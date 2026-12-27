<div class="badge-row">
  <span style="background: #f0fdf4; color: #16a34a; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(22,163,74,0.2);">⏱️ ~50 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; font-weight: 600; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# Auction Mechanisms: From First-Price to Second-Price

> Review the CPC and eCPM conversion in 12.2. We will assign slots using bids per click, then work out what the platform actually collects. [Section 8.3](../part8-e2e/e2e-advertising.md) turns incentive compatibility and individual rationality into model constraints.

A values a search ad click at ¥4 and B values it at ¥3. Both bid truthfully, so A ranks first. Will A pay ¥4, ¥3, or some other amount? The answer depends on the pricing rule and, in some auctions, what B can still get after losing the top slot.

The road there was anything but smooth. When Overture pioneered paid search in 1998 with a first-price auction, advertisers fell into a never-ending bidding chase; only after Google introduced the second-price idea in 2002 did the market stabilize; then around 2019, the leading programmatic exchanges collectively moved back to first-price. First-price → second-price → back to first-price — every step of this cycle embodies the deep logic of mechanism design.

After reading this chapter, you will be able to:

- Describe the allocation and pricing of multi-slot advertising with the **position auction** model, writing down the expected value $u_{is} = v_i \cdot x_s$ and the eCPM ranking rule
- Trace a cycle of **generalized first-price (GFP)** bids and distinguish a bidding pattern from a Nash equilibrium
- Prove that truthful bidding is a dominant strategy in the single-slot **second-price auction (Vickrey auction)**, and give the formal definitions of **incentive compatibility (IC)** and **individual rationality (IR)**
- Compute by hand the payments and utilities of the **generalized second price (GSP)** and **VCG** with multiple slots, and articulate their differences in truth-telling and revenue levels
- Verify "what happens when you misreport" with an interactive simulator, and complete 5 tiered practice problems

---

## 12.3.0 The Position Auction Model: Turning "Selling Ads" into a Math Problem

We first establish a framework that uniformly describes all auction scenarios. Suppose the page has $S$ ad slots and $N$ advertisers competing; advertiser $i$ has a **true valuation** $v_i$ for "one click" (this is private information the platform cannot see) and submits a **bid** $b_i$ to the platform (on a CPC basis, i.e., claiming how much they are willing to pay per click). Slots differ naturally in quality: the further forward a slot, the more likely it is to be clicked. We capture this with **position CTRs** $x_1 > x_2 > \cdots > x_S$, where $x_s$ is the click-through rate of slot $s$.

The expected value for advertiser $i$ to obtain slot $s$ is then:

$$u_{is} = v_i \cdot x_s$$

A click is worth $v_i$ yuan and occurs with probability $x_s$ in slot $s$. Their product is the advertiser’s expected value per impression before payment. In this simplified **position auction**, ads have equal quality and the click probability depends only on the slot.

The platform sees bid $b_i$ rather than private value $v_i$. The expected bid value per impression is $b_i x_s$. To get the eCPM used for ranking in 12.2, multiply by 1,000.

$$\text{eCPM}_{is} = 1000 \cdot b_i \cdot x_s$$

A ¥4 bid at a 0.40 click rate implies ¥1.60 per impression, or ¥1,600 per thousand. If the clearing price $p_i$ is ¥3, expected payment is only $3 \times 0.40 = 1.20$ yuan per impression. Subtract payment from gross value to obtain net utility $(v_i-p_i)x_s$.

### Same slots, different bills

Assign the bids of ¥4 and ¥3 to two slots with click rates of 0.40 and 0.20. Put the higher bidder first and the total reported value is $4\times0.40+3\times0.20=2.20$ yuan per impression. Swap the slots and it drops to $3\times0.40+4\times0.20=2.00$. Pairing the higher bid with the higher click rate gives the larger total.

Any auction mechanism can be split into two halves: the **allocation rule** decides "who wins which slot," and the **pricing rule** decides "how much they pay." The allocation rule determines market efficiency (whether good ads get good positions), while the pricing rule determines market honesty (whether advertisers are willing to report their true valuations). In the next three sections, we will see how the same allocation rule combined with three different pricing rules — first-price, second-price, and externality pricing — leads to radically different market shapes.

> The position auction model has two simplifying assumptions: slot CTR depends only on position (real systems also multiply by the ad's own quality score, i.e., ranking by $b_i \cdot q_i \cdot x_s$); and advertiser valuations are constant within one auction. Even so, it suffices to reveal every point of divergence in mechanism design — the separation of allocation and pricing, the trade-off between incentives and stability. All subsequent industrial complexity is addition built around this skeleton.

---

## 12.3.1 Repeated bids in a first-price auction

The most intuitive pricing rule is the **first-price auction**: the highest bidder wins and pays their own bid. Generalized to multiple slots this becomes the **generalized first-price (GFP)**: slots are allocated by ranking bids, and everyone pays their own bid. Overture used this mechanism to create paid search in 1998, and within a few years it plunged the entire market into chronic oscillation.

Where is the problem? Under first-price, your payment is completely tied to your declaration — bid higher and you pay more, bid lower and you save money. Suppose a single slot and two advertisers A and B with valuations $v_A = 1.10$ and $v_B = 1.05$ (yuan/click) respectively. The bidding dynamics across rounds unfold as follows:

| Round | A's bid | B's bid | Leader | Leader's utility that round (yuan/click) |
|---|---|---|---|---|
| 1 | 1.00 | **1.01** | B | 0.04 |
| 2 | 1.02 | **1.03** | B | 0.02 |
| 3 | 1.04 | **1.05** | B | 0.00 (bid reaches valuation, no profit left) |
| 4 | 1.04 | **0.90** (collapse and retreat) | A | 0.06 |
| 5 | **0.91** (cut to just enough to stay ahead) | 0.90 | A | 0.19 |
| 6 | 0.91 | **0.92** | B | 0.13 |
| 7 | **0.93** | 0.92 | A | 0.17 |
| … | Slow climb, collapsing again after approaching 1.05 | | | |

In round 4, B cuts its bid to ¥0.90. A still wins at ¥1.04, but could also win at ¥0.91. In round 5, that cut raises A’s gain per click from ¥0.06 to ¥0.19. In the next round, B can regain the lead with one extra cent.

This bidding strategy can produce a cycle. A **pure-strategy Nash equilibrium** is a pair of bids at which neither bidder can gain by changing its own bid alone. Suppose ties go to A and both bid ¥1.05. A would lose by lowering its bid and pay more by raising it. B could win only by bidding above its valuation, making a loss. This pair is an equilibrium.

![Oscillating bid curves of the GFP first-price auction](../images/part12-gfp-oscillation.svg)

A is blue and B is yellow. In round 3, B’s bid reaches its dashed valuation line. How much would B lose on each click if it raised the bid one more cent and won?

B would lose ¥0.01 per click. Bids tell us something about competition, but they can differ from valuations. When B bids ¥0.90 in round 4, a click is still worth ¥1.05 to B.

> Now keep the same ranking rule and charge the winner the second-highest bid. Check what happens when A again cuts its bid from ¥1.04 to ¥0.91.

---

## 12.3.2 The Second-Price Auction and Incentive Compatibility: Making Truth-Telling the Optimal Strategy

The fix was proposed by the economist William Vickrey in 1961 (for which he received the 1996 Nobel Prize in Economics). The **second-price auction**, also called the **Vickrey auction**: the highest bidder wins, but pays the **second-highest bid**. With a single slot, the winner pays "someone else's price," not "the price they themselves declared."

Why is this change so pivotal? We prove that under second-price, truthful bidding $b_i = v_i$ is a **dominant strategy** — no matter how others bid, telling the truth is no worse than any lie. Let your valuation be $v$ and the highest bid of the other advertisers be $B$; consider both directions of deviation:

- **Underbidding** $b<v$ can cost a win worth $v-B\geq 0$. If both bids win, both pay $B$.
- **Overbidding** $b>v$ can add a win worth $v-B\leq 0$. If both bids lose, both earn zero.

Return to round 4 of the table. Under single-slot second pricing, A wins at both ¥1.04 and ¥0.91 and pays ¥0.90 either way. The bid cut saves nothing.

### The Shrewd Paddle Agent

> The second-price auction is equivalent to entrusting an absolutely shrewd agent to raise the paddle on site for you: you tell them your floor price $v$, and they only ever raise the price to "just enough to beat the highest bid in the room." You don't need to guess your opponents or leave a profit margin — report the true floor price, and the agent automatically saves you to the limit. The sealed-bid second-price auction merely turns this agent into an institution.

This property has a formal name, and it is one of two core concepts running through this chapter and 8.3. **Incentive compatibility (IC)**: truthful reporting of one's valuation is a dominant strategy. Formally, for any misreport $b_i$:

$$u_i(v_i;\, v_i, \boldsymbol{b}_{-i}) \;\geq\; u_i(v_i;\, b_i, \boldsymbol{b}_{-i})$$

**Individual rationality (IR)** means that truthful participation gives at least the payoff of opting out. With zero payoff outside the auction, a winner must have $(v_i-p_i)x_s\geq 0$. We can substitute bid $b_i$ for value $v_i$ when the bidder reports truthfully.

> The EGA of [8.3](../part8-e2e/e2e-advertising.md) quantifies IC as **ex-post regret** (the most one could gain by misreporting; IC $\Leftrightarrow$ regret = 0) and writes it into the loss function; what the Sigmoid payment rate guarantees is precisely IR. The definitions in this chapter are the economic origin of that end-to-end machinery — mechanism design is shifting from a "post-processing rule" to a "differentiable model constraint."

> Truthful bidding is **weakly dominant** in the single-slot second-price auction. Other bids can tie it. With two slots, a lower bid can also move an advertiser from the first slot into a cheaper second slot.

---

## 12.3.3 Standard GSP and a slot conversion example

**Standard GSP with equal quality** ranks bidders by descending bid. Write $b_i$ for the bid at rank $i$ and $r$ for the reserve per click. Discard bids below the reserve. Each winner pays the next bid, subject to the reserve. Even the last displayed bidder can have a runner-up who missed out on a slot. If there is no eligible runner-up, the price is $r$. See [Edelman, Ostrovsky and Schwarz on generalized second-price auctions](https://web.stanford.edu/~ost/papers/gsp.pdf).

$$p_i^{\mathrm{GSP}} = \max(r,b_{i+1})$$

**Slot conversion example.** Try a different pricing rule. Take the next bidder’s expected bid value per impression in the next slot, $b_{i+1}x_{i+1}$. Divide by the current click probability $x_i$ and apply the reserve. For the last occupied slot this exercise charges $r$ because there is no next occupied slot to convert.

$$p_i^{\mathrm{conv}}=\max\left(r,\frac{b_{i+1}x_{i+1}}{x_i}\right)$$

The three click rates are 0.40, 0.20 and 0.10. The reserve is ¥0.50. A, B and C bid their true values of ¥4, ¥3 and ¥2. **Standard GSP** charges ¥3, ¥2 and ¥0.50 per click. The table below uses the **slot conversion example**.

| Slot | CTR | Bidder | Bid | Converted CPC | Expected payment per impression | Utility $(v_i-p_i)x_i$ |
|---|---|---|---|---|---|---|
| 1 | 0.40 | A | 4.0 | $3.0 \times 0.20 / 0.40 = \mathbf{1.50}$ | 0.60 | $(4-1.5)\times 0.40 = 1.00$ |
| 2 | 0.20 | B | 3.0 | $2.0 \times 0.10 / 0.20 = \mathbf{1.00}$ | 0.20 | $(3-1.0)\times 0.20 = 0.40$ |
| 3 | 0.10 | C | 2.0 | Reserve price $r = \mathbf{0.50}$ | 0.05 | $(2-0.5)\times 0.10 = 0.15$ |

Check A’s units. Under the conversion rule, $1.50 \times 0.40=0.60$ yuan is the expected payment per impression, or ¥600 per thousand. Under standard GSP, A pays ¥3 per click, giving an expected payment of ¥1.20 per impression.

![In the slot conversion example B contributes ¥0.60 per impression. Dividing by A’s click rate of 0.40 gives ¥1.50 per click.](../images/part12-gsp-formula.svg)

**Can second place be more profitable?** Switch to two slots with click probabilities of 0.40 and 0.30 and a reserve of ¥0.20. Only A and B participate, with values of ¥4 and ¥3. If both bid truthfully, standard GSP gives A $(4-3)\times0.40=0.40$ yuan per impression. The conversion example charges $3\times0.30/0.40=2.25$ yuan per click and leaves A ¥0.70 per impression.

If A bids ¥2, B moves up and A pays the reserve in slot 2 under either rule. A’s utility rises to $(4-0.20)\times0.30=1.14$ yuan. The savings outweigh the loss of clicks. This single counterexample shows that standard GSP does not guarantee optimality of truthful bidding.

> A standard position auction can have an envy-free symmetric Nash equilibrium (SNE). At such prices no bidder prefers another slot at that slot’s current price. This condition describes a set of bids and prices. It does not require all bidders to bid their values.

---

## 12.3.4 The VCG Mechanism: Pricing "Externalities"

**VCG (Vickrey–Clarke–Groves)** charges each bidder for the value others lose when that bidder participates. Remove the bidder, reassign the remaining slots, and compare the two outcomes. Let $W_{-i}$ denote the total reported value of everyone else before payments.

$$P_i = W_{-i}^{\mathrm{without}\ i} - W_{-i}^{\mathrm{with}\ i}$$

$P_i$ is the expected charge per impression. Divide by the click probability of the assigned slot to obtain the price per click, $p_i=P_i/x_{s(i)}$. With a reserve, treat an empty slot as an opportunity the platform retains at value $r$ per click.

### Start with one slot

> A, B and C bid ¥4, ¥3 and ¥2. Remove A and B takes the only slot. C remains out either way. Only B’s allocation changes, so the charge reflects B’s ¥3 alone.

If the runner-up clears the reserve, the reported value gained is $b_2x_1$. The winner pays $b_2x_1/x_1=b_2$ per click. With no eligible runner-up, the empty slot contributes $r$ per click. This recovers the single-slot second-price auction.

Now work a complete two-slot example. Advertisers A, B, and C have valuations $v = 4, 3, 2$, bidding truthfully; slots $x_1 = 0.40,\ x_2 = 0.20$ (C misses the list). The allocation is still A $\to$ slot 1, B $\to$ slot 2. Compute the externalities one by one:

**A (slot 1)**: without A, B moves up to slot 1 ($3 \times 0.40 = 1.2$) and C moves up to slot 2 ($2 \times 0.20 = 0.4$), so others' total welfare is $1.6$; with A, B is at slot 2 ($0.6$) and C misses the list ($0$), totaling $0.6$. The externality is $P_{\text{A}} = 1.6 - 0.6 = 1.00$, the per-click payment is $1.00 / 0.40 = 2.50$, and utility is $(4 - 2.5) \times 0.40 = 0.60$.

**B (slot 2)**: without B, C gets slot 2 ($2 \times 0.20 = 0.4$) while A stays put ($1.6$), totaling $2.0$; with B, C misses the list, totaling $1.6$. The externality is $P_{\text{B}} = 2.0 - 1.6 = 0.40$, the per-click payment is $0.40 / 0.20 = 2.00$, and utility is $(3 - 2) \times 0.20 = 0.20$.

![Removing A raises the combined value for B and C from 0.60 to 1.60, so A pays 1.00 per impression or 2.50 per click.](../images/part12-vcg-externality.svg)

Cover A’s own value and track the other two bidders. B loses 0.60 by moving down one slot. C loses 0.40 by losing its slot entirely. Their losses add to 1.00 per impression. At a click probability of 0.40, charging 2.50 per click gives the same expected payment.

**C (misses the list)**: without C the others are unchanged, so the externality is 0, payment is 0, utility is 0.

B’s bill involves C alone because A stays in place. For A’s bill, standard GSP would charge B’s bid of ¥3. VCG adds B’s gain from moving up one slot and C’s gain from entering the page.

**Why is truthful bidding weakly dominant?** Hold the other bids fixed. Substitute $P_i$ into the bidder’s utility to get

$$u_i = v_i x_{s(i)} - P_i = \left(v_i x_{s(i)} + W_{-i}^{\mathrm{with}\ i}\right) - W_{-i}^{\mathrm{without}\ i}$$

The final term is independent of the bidder’s report. With a truthful bid the auction maximizes exactly the quantity in parentheses. No other bid can make that quantity larger. This reasoning works for any fixed bids from the others.

### What changes when we add a third slot?

Return to the simulator’s three slots with click rates 0.40, 0.20 and 0.10, bids of ¥4, ¥3 and ¥2, and a reserve of ¥0.50. For $k$ slots, set $x_{k+1}=0$ and fill missing bids with $r$. Removing the bidder in slot $s$ moves the bidders below up one slot. Multiply each gain in click probability by the corresponding bid and add the results.

$$P_s = \sum_{j=s}^{k}(x_j-x_{j+1})\max(r,b_{j+1}),\qquad p_s=P_s/x_s$$

Remove A. B gains $0.20\times3$, C gains $0.10\times2$, and the platform regains the last slot worth $0.10\times0.50$. These total ¥0.85 per impression, so A pays $0.85/0.40=2.125$ yuan per click. B’s bill uses the last two terms, giving $0.25/0.20=1.25$ yuan. C pays $0.05/0.10=0.50$ yuan. After sorting, a single pass from the last slot upward gives all the charges.

---

## 12.3.5 GSP vs VCG Comparison and the "Return to First-Price"

Place the three mechanisms side by side and the differences are plain:

| Dimension | GFP (generalized first-price) | GSP (generalized second price) | VCG |
|------|----------------|----------------|-----|
| Truthful bidding | Shading may pay | A lower slot can be more profitable | Weakly dominant |
| Price per click | Own bid | Next bid subject to reserve | Value displaced divided by slot CTR |
| After sorting | Read the winning bid | Look one rank ahead | Sum from the last slot upward |
| A’s CPC in the three-slot example | ¥4.00 | ¥3.00 | ¥2.125 |
| A’s net utility per impression | ¥0 | ¥0.40 | ¥0.75 |

![GFP/GSP/VCG three-mechanism comparison](../images/part12-auction-compare.svg)

Keep each bid equal to its valuation and check the three prices in the table. The simulator also shows the slot conversion example. Its ratio of adjacent click rates brings A’s charge down to ¥1.50 in that row.

<iframe title="Change bids and compare auction payments" src="../viz/part12-auction.html?embed&vizId=part12-auction" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

Now change only B’s bid, from ¥3 to ¥2.50. The rankings stay fixed. Under standard GSP, B still pays ¥2 but A’s charge falls to ¥2.50. Recalculate A’s VCG price. The first term becomes $0.20\times2.50$, giving $0.75/0.40=1.875$ yuan.

> 📌 **Industry Update** (public industry information as of the time of writing; the timeline follows industry reports): around 2019, leading ADXs including Google moved wholesale from second-price to **first-price auctions**. The following is the full story of that transition.

The story should have ended here, but programmatic trading rewrote the ending. With the spread of **header bidding** and programmatic open auctions, a single impression is resold through multi-level chains of SSP → ADX → DSP, with each level possibly taking a cut — the second-price auction's "second-highest price" became opaque after multi-level resale: a DSP wins the auction yet cannot figure out whose "second price" it ultimately paid. So around 2019, leading ADXs including Google moved wholesale to **first-price auctions**: you pay what you bid, and the bill is crystal clear.

The cost of the return to first-price is that truth-telling is no longer guaranteed by the mechanism — the bid directly equals the payment, over-bidding means over-paying, and the mechanism's honesty constraint disappeared. The gap is filled by algorithms: **bid shading** became the DSP's core competency — using historical bidding data to estimate "the probability distribution of winning traffic at bid $b$," performing expected-value optimization between bid and win rate, and pressing the bid down toward "the lowest price that still wins." History completed an ironic full circle: first-price was replaced by second-price for its instability, and second-price was taken back by first-price for its opacity — only this time, the "first-price" comes with statistically-learning-driven smart bidding rather than the naked game-playing of the GFP era.

> Before calculating a bill, identify the ranking rule, the pricing rule and the treatment of vacancies and reserves. Changing even one of these can change the answer.

---

## 12.3.6 Convergence with Recommender Systems

Looking back across this chapter, auctioning is the great watershed between advertising and recommendation. Recommender systems are one-sided optimization: content cannot lie about its own value, and the system only needs to align with user interests; advertising is a three-way game — users want experience, advertisers want ROI, the platform wants revenue — and advertisers' valuations are private information. Only with private information is lying possible, and only when lying is possible is mechanism design needed — the first lesson for recommendation engineers moving into advertising is often to make up this chapter's game-theoretic perspective.

But the two technical routes are converging. The first direction is **smart bidding**: products like OCPC let advertisers report only a target conversion cost, the platform bids on their behalf and converts the bid into the ranking model — the bid is no longer a post-processing multiplier on the ranking score, but enters the model as a feature and calibration term, and the eCPM constraint is embedded into ranking itself. The second direction is more radical: the **EGA** of [8.3](../part8-e2e/e2e-advertising.md) embeds token-level bidding into the generation process — allocation uses bids to guide generation probability, payment uses an independent network to learn an IC-compliant payment function, and ex-post regret is written into Lagrangian optimization as a constraint. The second-price auction's core idea of "decoupling payment from declaration" is reborn in generative models in the form of "decoupling allocation from payment."

The role of mechanism design has therefore undergone a fundamental migration: from a **post-processing rule** (running an auction settlement after ranking completes) to an **end-to-end constraint** (writing IC/IR into the loss function, turning the payment function into a learnable network). This trend is good news for recommendation engineers — the ranking modeling skills you honed in 3.x remain the foundation, while this chapter's mechanism design vocabulary (IC, IR, externality, equilibrium) is becoming the entry threshold for ad algorithms. Only by understanding auctions can you understand the economic skeleton of advertising systems.

---

## Common mistakes in 12.3

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Assuming truthful bids always win on utility | A should always bid ¥4 | The cheaper second slot can give A greater utility | Compare net utility across slots |
| 2 | Computing VCG's externality as one's own lost profit | "I pay however much less I'd earn without me" | VCG charges the damage you cause **to others**, not your own opportunity cost | Always compute with "the difference in others' total welfare," independent of your own valuation |
| 3 | Believing first-price is naturally truth-telling | "You pay your own bid, so misreporting is pointless" | Under first-price, bid and payment are tied; shading down saves money and raising grabs slots — both are profitable | Under first-price, truth-telling is filled in by bid shading strategy, not guaranteed by the mechanism |
| 4 | Mixing the two rules | A pays ¥1.50 under standard GSP | This uses the conversion rule | Under equal-quality standard GSP, A pays ¥3 |
| 5 | Assuming the last winner always pays the reserve | Ignoring bidder 3 when two slots are sold | A losing bid can still set the price | Standard GSP charges the second winner $\max(r,b_3)$ |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Position auction | $u_{is} = v_i \cdot x_s$, allocate by eCPM ranking | The unified framework for multi-slot ad pricing |
| Allocation + pricing dichotomy | The allocation rule sets efficiency; the pricing rule sets honesty | The key to reading any auction mechanism |
| GFP | Pay own bid | Check whether a lower bid still wins |
| Vickrey | Pay the second-highest bid subject to reserve | Truthful bidding is weakly dominant for one slot |
| Standard GSP with equal quality | $p_i=\max(r,b_{i+1})$ | A losing bid can set the price |
| VCG | Pay for others’ lost value | With fixed slot CTRs, compute from the bottom up |
| Return to first-price | After Header Bidding, ADXs went first-price, bid shading filled the gap | Mechanism properties can be reallocated by algorithms and market structure |

### Common questions

**Q1: Where do GSP and single-slot second-price differ?**
> Bidding lower in a single-slot auction can lose the entire opportunity. In a multi-slot auction, a lower bid can still win a cheaper slot. Standard GSP still uses the next bid, yet truthful bidding can give lower utility.

**Q2: Since VCG has better theoretical properties, why doesn't industry buy in?**
> VCG is cheap to compute after sorting in this position model. With constraints on which ads may appear together or how often, removing one winner may change the entire allocation. The simple sum may no longer apply, and explaining the bill means reconstructing what would have happened without that bidder.

**Q3: After the return to first-price, how does a DSP avoid overpaying?**
> A: The mechanism no longer "pays only the second price" for you; the DSP must do its own bid shading: use historical bidding data to estimate "the probability of winning traffic at bid $b$," perform expected-value optimization between win rate and payment, and press the bid toward the lowest winning point. Bidding strategy turns from "report the true valuation" into a statistical learning problem — which is exactly why it became the DSP's core competency.

### Connections to Other Chapters

- **12.2** explains the conversion between per-click and per-thousand units. Choose the bid or the clearing price first, then apply the click rate.
- **8.3** (end-to-end generative advertising, EGA) — the IC/IR definitions of this chapter are quantified in EGA as ex-post regret and written into the loss function; EGA's "decoupling allocation from payment" is exactly the end-to-end rebirth of the second-price idea of "decoupling payment from declaration."
- **3.x** covers click prediction. Under per-click pricing, predicted CTR affects the expected payment per impression.
- **5.3** (evolution of the generative paradigm) — the overall thread of end-to-end generative approaches is the backdrop for understanding the "mechanisms embedded in models" trend of 12.3.6.

---

## Practice Problems

**Problem 12.3.1 — Position Auction and eCPM Ranking** 🟢 Easy

Advertiser A has valuation $v_A = 5$ and bid $b_A = 2.0$; advertiser B has valuation $v_B = 3$ and bid $b_B = 2.5$ (both CPC). Slot CTRs are $x_1 = 0.40$ and $x_2 = 0.10$.
(a) Under the platform's ranking rule, which slot does each advertiser get?
(b) What is each advertiser's expected value $u_{is}$ for the slot they obtain?
(c) If this is display advertising (single slot), who wins? Verify with eCPM.

<details>
<summary>Show solution</summary>

**Approach:** Rank by eCPM; the higher bidder gets the higher-CTR slot.

- (a) $b_B = 2.5 > b_A = 2.0$, so B $\to$ slot 1 and A $\to$ slot 2.
- (b) $u_{B,1} = 3 \times 0.40 = 1.20$; $u_{A,2} = 5 \times 0.10 = 0.50$.
- (c) B wins the single slot. B’s bid eCPM is $1000\times2.5\times0.40=1000$ yuan. A’s is $1000\times2.0\times0.40=800$ yuan.

**Key points:**
- Allocation follows declared bids, not valuations — valuations are private information, invisible to the platform.
- Expected value is computed with valuations (advertiser's perspective), ranking with bids (platform's perspective); the two must not be mixed.

</details>

---

**Problem 12.3.2 — Two pricing rules for three slots** Basic

Let $b=(5,3,1)$, $v=(6,4,2)$, $x=(0.40,0.20,0.10)$ and $r=0.30$. Use the slot conversion rule to find each price per click, expected payment per impression and net utility. What prices per click would standard GSP charge with equal quality?

<details>
<summary>Show solution</summary>

**Approach** Apply $p_i=\max(r,b_{i+1}x_{i+1}/x_i)$ to slots 1 and 2. The last slot pays the reserve.

| Slot | Bidder | Converted CPC | Expected payment per impression | Utility $(v_i-p_i)x_i$ |
|---|---|---|---|---|
| 1 | 1 | $3.0 \times 0.20 / 0.40 = 1.50$ | 0.60 | $(6 - 1.5) \times 0.40 = 1.80$ |
| 2 | 2 | $1.0 \times 0.10 / 0.20 = 0.50$ | 0.10 | $(4 - 0.5) \times 0.20 = 0.70$ |
| 3 | 3 | $r = 0.30$ | 0.03 | $(2 - 0.3) \times 0.10 = 0.17$ |

**Key points:**
- Standard GSP charges ¥3, ¥1 and ¥0.30 per click. No other bidder follows bidder 3, so the reserve applies.
- The converted first price of ¥1.50 is half the standard GSP price because $x_2/x_1=0.50$ and the reserve does not bind.

</details>

---

**Problem 12.3.3 — VCG Two-Slot Externality Computation** 🟡 Medium

Advertisers A, B, and C have valuations $v = (5, 3, 1)$, bidding truthfully; two slots $x_1 = 0.40,\ x_2 = 0.20$.
(a) Compute A's and B's VCG per-click payments and utilities (C misses the list and pays 0).
(b) Verify: if there is only one slot, A's per-click payment is exactly the second-highest bid.

<details>
<summary>Show solution</summary>

**Approach:** For each winner, compute "others' welfare without them − others' welfare with them."

- (a) **A (slot 1)**: without A, B $\to$ slot 1 ($3 \times 0.4 = 1.2$) and C $\to$ slot 2 ($1 \times 0.2 = 0.2$), totaling $1.4$; with A, B $\to$ slot 2 ($0.6$) and C misses the list ($0$), totaling $0.6$. $P_{\text{A}} = 0.8$, per-click payment $0.8 / 0.4 = 2.0$, utility $(5 - 2) \times 0.4 = 1.2$.
  **B (slot 2)**: without B, C $\to$ slot 2 ($0.2$) and A stays put ($2.0$), totaling $2.2$; with B, the total is $2.0$. $P_{\text{B}} = 0.2$, per-click payment $0.2 / 0.2 = 1.0$, utility $(3 - 1) \times 0.2 = 0.4$.
- (b) With a single slot, A's externality $= $ the welfare B could have obtained, $v_2 x_1 = 1.2$; the per-click payment $= 1.2 / 0.4 = 3.0 = v_2$, i.e., the second-highest bid. VCG degenerates to second-price with a single slot.

**Key points:**
- B's harm falls on C, who was pushed off the list, not on A — externalities are accounted precisely by "each person's displacement."
- The utility rewriting $u_i = \text{true total welfare} - \text{constant}$ is the proof skeleton of VCG truth-telling.

</details>

---

**Problem 12.3.4 — When is it worth dropping to second place?** Challenge

Use two slots with click rates 0.40 and 0.30, a reserve of ¥0.20 and valuations of ¥4 for A and ¥3 for B. Calculate standard GSP with equal quality first, then compare with the slot conversion example.
(a) When both bid truthfully, what is A's utility?
(b) What is A's utility if A bids 2.0 instead? What does this show?
(c) If B bids ¥1, is A better off bidding ¥2 or ¥4? Compare both bids with taking the second slot.

<details>
<summary>Show solution</summary>

**Approach:** Compute utilities case by case, examining "how the same strategy performs under different rivals' bids."

- (a) A takes the top slot. Standard GSP gives $(4-3)\times0.40=0.40$ yuan. The conversion rule charges $3\times0.30/0.40=2.25$ yuan per click and leaves $(4-2.25)\times0.40=0.70$ yuan.
- (b) A moves to the second slot. Both rules give $(4-0.20)\times0.30=1.14$ yuan, more than either result in (a).
- (c) A ranks first at both ¥2 and ¥4. **The two bids give the same utility.** Standard GSP leaves $(4-1)\times0.40=1.20$ yuan. The conversion rule leaves $(4-0.75)\times0.40=1.30$ yuan. Bidding ¥0.80 to take slot 2 gives only ¥1.14.

**Key points:**
- Part (b) supplies a counterexample to the claim that truthful bidding always maximizes utility.
- The bid cut in (c) did not change A’s rank. Always check whether a lower bid changes the assigned slot.

</details>

---

**🏆 Problem 12.3.5 — Proof: Deviating from the Valuation in a Single-Slot Second-Price Auction Yields No Utility Gain**

Consider a single-slot second-price auction. Your valuation is $v > 0$, the highest bid of the other advertisers is $B \geq 0$, and your bid is $b \geq 0$. Utility: if you win, $u = v - B$; if you lose, $u = 0$. Prove that for any $b$ and any $B$: $u(v; b, B) \leq u(v; v, B)$, and that the conclusion is "no utility gain" rather than "strictly better."

<details>
<summary>Show solution</summary>

**Approach:** Split into two cases by deviation direction, comparing the position of $b$ versus $v$ relative to $B$ on the win/loss boundary.

Denote the utility from bidding $b$ as $u(b)$ and from the truthful bid $v$ as $u(v)$. Note that the payment is always $B$ (independent of $b$); utility differences come only from changes in winning or losing.

**Underbid $b<v$.** A change in outcome can only turn a win into a loss. The original win was worth $v$ and cost $B\leq v$, so giving it up can at best break even.

**Overbid $b>v$.** A change in outcome can only turn a loss into a win. The new win costs $B\geq v$ and gives utility $v-B\leq0$.

Use a fixed rule to break ties. Both inequalities allow equality and cover tied bids. If $B=v$, winning and losing both yield zero. Thus $u(v;b,B)\leq u(v;v,B)$ for all $b,B$, so truthful bidding is weakly dominant.

**Key points:**
- Proof skeleton: payment decoupled from declaration $\Rightarrow$ utility differences arise only on the win/loss boundary $\Rightarrow$ each deviation direction loses on one interval.
- This is exactly the zero ex-post regret special case in 8.3: $\max_b [u(v; b, B) - u(v; v, B)] = 0$ holds for every $B$.

</details>
