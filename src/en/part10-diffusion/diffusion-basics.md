<div class="badge-row">
  <span style="background: #fef9ec; color: #d97706; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">⏱️ ~34 min read</span>
  <span style="background: #fef2f2; color: #dc2626; padding: 4px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid rgba(100,100,100,0.15);">🎯 Advanced</span>
</div>

# Diffusion Model Basics for Recommendation

> Read the two paradigms in [1.1](./../part1-introduction/recommender-system-basics.md) and the generative paradigm evolution in [5.3](./../part5-trends/generative-trend.md) first. This chapter is the "technical groundwork" for deploying diffusion in recommendation; the concrete methods in 10.2/10.3 all build on it.

In [5.3](./../part5-trends/generative-trend.md) we discussed, at the architecture level, how diffusion models and Transformers complement each other. This section systematically reviews the **core technical principles** of diffusion models, with emphasis on the **special considerations and design choices** when applying them to recommendation. The theoretical foundation comes mainly from **DDPM**, while **DiffRec** is the representative work for recommendation applications.

The core idea of diffusion models can be summarized as two inverse Markov processes: **forward diffusion** gradually adds noise to data, and **reverse denoising** learns to recover the original data from noise. After reading this section, you will understand this mechanism and why it can serve as a "generative tool" for recommender systems.

After reading this section, you will be able to:

- **Write** the single-step transition of forward diffusion and the direct sampling formula for any t (reparameterization)
- **Distinguish** data-space diffusion from latent-space diffusion, and explain why recommendation prefers the latter
- **Describe** the ELBO training objective and the two parameterizations: ε-prediction and x₀-prediction
- **Explain** noise scale control in recommendation, inference starting-point selection, conditional generation, and the two guidance strategies
- Complete 4 tiered practice problems, and try the interactive "forward/reverse" demo at the end

---

## 10.1.0 Two Operating Spaces of Diffusion Models

By operating space, diffusion models fall into two main families:

**Data-space diffusion (pixel-space diffusion)** — diffusion and denoising happen directly in the raw data space (image pixels; interaction vectors in recommendation). The representative work is **DDPM**. It is theoretically more direct, but iterating in a high-dimensional raw space is computationally expensive, and it is especially inefficient for high-resolution data or long sequences.

**Latent diffusion models (LDM)** — an encoder (VAE / autoencoder) first compresses the raw data into a low-dimensional **latent representation space**; diffusion and denoising happen there, followed by decoding back to the original space. The representative work is **Stable Diffusion**. Pipeline: encode $\boldsymbol{z}=\mathcal{E}(\boldsymbol{x})$ → diffuse on $\boldsymbol{z}$ → decode $\hat{\boldsymbol{x}}=\mathcal{D}(\boldsymbol{z}_0)$. If the dimension drops from $d$ to $d'$ ($\ll d$), the computation can shrink by a factor of $(d/d')^2$.

![Diffusion model taxonomy: data space vs latent space](../images/part10-diffusion-taxonomy.svg)

> In recommendation, **latent diffusion is far more common**, for three reasons: ① **efficiency** — recommendation deals with large-scale behavior sequences and item features, so operating in the raw space is unacceptable; ② **semantics** — the latent space offers a more compact, semantic representation that fits user interest / item attribute modeling; ③ **flexibility** — it integrates easily with existing architectures such as CF and GNN. Hence the methods in this part mostly diffuse in item embedding or user feature spaces rather than operating directly on the sparse interaction matrix.

---

## 10.1.1 Forward Noising and Reverse Denoising

### The Forward Diffusion Process

Given a data sample $\boldsymbol{x}_0 \sim q(\boldsymbol{x}_0)$, the forward process adds Gaussian noise over $T$ steps, building latent variables $\boldsymbol{x}_{1:T}$. Each step transitions as:

$$q(\boldsymbol{x}_t | \boldsymbol{x}_{t-1}) = \mathcal{N}(\boldsymbol{x}_t; \sqrt{1-\beta_t}\boldsymbol{x}_{t-1}, \beta_t\boldsymbol{I})$$

Choose $0<\beta_t<1$ at each step. Combining the independent Gaussian increments lets us sample any time directly.

$$q(\boldsymbol{x}_t | \boldsymbol{x}_0) = \mathcal{N}(\boldsymbol{x}_t; \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0, (1-\bar{\alpha}_t)\boldsymbol{I})$$

Equivalently:

$$\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, \boldsymbol{I})$$

where $\alpha_t = 1-\beta_t$ and $\bar{\alpha}_t = \prod_{i=1}^{t}\alpha_i$. This allows efficient sampling of any timestep during training, without executing the forward process step by step.

For a fixed input the conditional distribution approaches a standard Gaussian only if $\bar\alpha_T\to0$. With $\beta_t=1/(t+1)^2$, each factor is $t(t+2)/(t+1)^2$. Cancellation gives $\bar\alpha_T=(T+2)/(2T+2)\to1/2$, leaving part of the signal.

### The Reverse Denoising Process

The reverse process starts from $\boldsymbol{x}_T$ and gradually recovers the original data through a learned denoising network. Each denoising step transitions as:

$$p_\theta(\boldsymbol{x}_{t-1} | \boldsymbol{x}_t) = \mathcal{N}(\boldsymbol{x}_{t-1}; \boldsymbol{\mu}_\theta(\boldsymbol{x}_t, t), \boldsymbol{\Sigma}_\theta(\boldsymbol{x}_t, t))$$

The mean $\boldsymbol{\mu}_\theta$ and covariance $\boldsymbol{\Sigma}_\theta$ are parameterized by a neural network; in practice the covariance is often fixed as $\sigma^2(t)\boldsymbol{I}$, and the mean is the focus of learning.

![Forward diffusion and reverse denoising processes](../images/part10-forward-backward.svg)

The interactive demo below lets you see how a "user interaction vector" is gradually noised into static and then recovered by denoising:

Starting at step 4, how many denoiser calls take us to 0 one step at a time? Four. During training we can sample a single time and construct its noisy input directly.

<iframe title="Compare forward noising with reverse denoising" src="../viz/part10-diffusion.html?embed&vizId=part10-diffusion" style="width:100%; height:520px; border:none; display:block;" loading="lazy"></iframe>

Click "Next step" or "Autoplay" and watch the signal cells — a clear interaction pattern in the forward pass — get progressively drowned in noise, then recovered by reverse denoising. This is the full process of a diffusion model "sculpting" the target data.

---

## 10.1.2 Training Objective and Two Parameterizations

### From ELBO to the Simplified Loss

Diffusion models are trained by maximizing the evidence lower bound (ELBO) of the log-likelihood of $\boldsymbol{x}_0$:

$$\log p(\boldsymbol{x}_0) \geq \underbrace{\mathbb{E}_{q(\boldsymbol{x}_1|\boldsymbol{x}_0)}[\log p_\theta(\boldsymbol{x}_0|\boldsymbol{x}_1)]}_{\text{reconstruction term}} - \sum_{t=2}^{T}\underbrace{\mathbb{E}[D_{\text{KL}}(q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t,\boldsymbol{x}_0) \| p_\theta(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t))]}_{\text{denoising matching term}}-D_{\mathrm{KL}}(q(\boldsymbol{x}_T\mid\boldsymbol{x}_0)\|p(\boldsymbol{x}_T))$$

The reconstruction term measures the ability to recover $\boldsymbol{x}_0$ from $\boldsymbol{x}_1$; the denoising matching term forces the learned reverse transition $p_\theta$ to align with the true posterior $q(\boldsymbol{x}_{t-1}|\boldsymbol{x}_t,\boldsymbol{x}_0)$. At inference time we do not know $\boldsymbol{x}_0$, so we must train the network $p_\theta$ to approximate this ideal process. The final term compares the terminal distribution with the prior. With a fixed schedule and prior, it has no effect on denoiser parameter updates.

### Two Parameterizations

The denoising network can adopt two parameterizations:

**1. Predicting the noise $\boldsymbol{\epsilon}$** (the DDPM standard):

$$\mathcal{L}_{\epsilon} = \mathbb{E}_{t, \boldsymbol{x}_0, \boldsymbol{\epsilon}}[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t)\|^2]$$

**2. Predicting the original data $\boldsymbol{x}_0$**:

$$\mathcal{L}_{x_0} = \mathbb{E}_{t, \boldsymbol{x}_0, \boldsymbol{\epsilon}}[\|\boldsymbol{x}_0 - \hat{\boldsymbol{x}}_\theta(\boldsymbol{x}_t, t)\|^2]$$

Fix $x_t$ and let $a=\bar\alpha_t$. For $0<a<1$, convert predictions using $\hat x_0=(x_t-\sqrt{1-a}\,\hat\epsilon)/\sqrt a$. Subtract the true value and square to get

$$\|\epsilon-\hat\epsilon\|^2=\frac{a}{1-a}\|x_0-\hat x_0\|^2.$$

The noise loss weights reconstruction error differently at each step. Averaging uniformly over steps generally gives different objectives. Predicting the clean interaction vector gives item scores directly.

![Two parameterizations: predicting noise ε vs predicting the original data x₀](../images/part10-parameterization.svg)

![A training example jumps directly to one noisy state. Serving follows a sequence of reverse steps before ranking items.](../images/part10-diffusion-train-sample.svg)

If training samples step 80, the closed-form expression constructs the noisy vector directly. It takes one call to the denoiser to score that example. At serving time, a sampler starting at step 20 and moving back one step per call needs 20 calls. A partially noised starting vector also retains some of the user’s history.

### The Sampling Process

When the terminal distribution is close to standard Gaussian, start at $x_T\sim\mathcal N(0,I)$ and denoise for $t=T,\ldots,1$.

$$\boldsymbol{x}_{t-1} = \frac{1}{\sqrt{1-\beta_t}}\left(\boldsymbol{x}_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t)\right) + \sigma_t \boldsymbol{z}$$

The last step yields $x_0$.

### The Sculptor and the Block of Stone

> Forward diffusion is like gradually hammering an intact marble block into a pile of rubble (noising); reverse denoising is like a sculptor who, guided by an "afterimage," chisel by chisel carves the rubble back into a human figure (denoising). x₀-prediction means the sculptor always imagines directly "what the final figure looks like," which is easier than staring at "the pile of rubble just knocked off" — this is exactly why recommendation prefers it.

---

## 10.1.3 Special Designs for Recommendation

Unlike image generation, diffusion in recommendation involves two special designs:

**Noise scale control** — standard DDPM diffuses data to a pure Gaussian ($\bar{\alpha}_T \to 0$), but in recommendation completely losing historical preference makes generation harder. So a noise scale parameter $s$ limits the maximum strength, keeping part of the original signal even at $t=T$:

$$1 - \bar{\alpha}_t = s \cdot \left[\alpha_{\min} + \frac{t-1}{T-1}(\alpha_{\max} - \alpha_{\min})\right]$$

Here $s\in(0,1)$ controls the upper bound of the overall noise strength, and $\alpha_{\min},\alpha_{\max}$ delimit the interval over which the noise ratio grows linearly with $t$ (this design comes from DiffRec and has been widely adopted by subsequent diffusion recommender works).

**Inference starting-point selection** — inference can start reverse denoising from a partially noised state $\boldsymbol{x}_{T'}$ ($T'<T$), which both leverages denoising to fix noise in the raw interactions and preserves enough personalization information.

### Conditional Generation and Controllability

Recommendation wants generation controlled by user history / context. Conditional information can be injected into the denoising network: direct concatenation, additive fusion, or **cross-attention** in a Transformer. The conditional loss:

$$\mathcal{L}_{\text{cond}} = \mathbb{E}_{t, \boldsymbol{x}_0, \boldsymbol{\epsilon}, \boldsymbol{c}}[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t, \boldsymbol{c})\|^2]$$

At inference, two main strategies steer the generation direction:

**1. Classifier-guided** — use gradients of a pretrained classifier $p_\phi(y|\boldsymbol{x}_t)$ to push toward the target class:

$$\hat{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t) - \gamma \cdot \sqrt{1-\bar{\alpha}_t} \nabla_{\boldsymbol{x}_t} \log p_\phi(y|\boldsymbol{x}_t)$$

In recommendation, a sequential recommendation model can serve as the "classifier," guiding generation toward interaction sequences consistent with the history. Substitution in the reverse update cancels two minus signs. The mean shifts by $+\gamma\beta_t\nabla_{x_t}\log p_\phi(y\mid x_t)/\sqrt{1-\beta_t}$. In one dimension, a gradient of 1 with $\gamma=1$ and $\beta_t=0.1$ gives about $+0.1054$.

**2. Classifier-free guidance** — during training, replace the condition $\boldsymbol{c}$ with an empty placeholder $\Phi$ with probability $p_u$; at inference:

$$\hat{\boldsymbol{\epsilon}} = (1 + \gamma) \cdot \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t, \boldsymbol{c}) - \gamma \cdot \boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t, t, \Phi)$$

Large $\gamma$ → more personalized but potentially lower quality; small $\gamma$ → more diverse but less personalized. **More commonly used** in recommendation.

![Two guidance strategies: steering the generation direction](../images/part10-guidance.svg)

**Example conditional design (sequential recommendation):** condition on the user's historical interaction sequence, encode it with a Transformer encoder into $\boldsymbol{c}_{n-1} = \text{T-enc}(\boldsymbol{e}_{1:n-1})$, and guide diffusion to generate the target item embedding — combining sequence modeling (Transformer) with generative modeling (diffusion). DreamRec adopts exactly this architecture.

> In recommendation, diffusion does **not** primarily aim to end-to-end replace discriminative models; instead, its **generative capability + random sampling** provides tools for two concrete problems: data sparsity and recommendation diversity. This is the through-line for understanding 10.2/10.3.

---

## Common mistakes in 10.1

| # | Mistake | Example | Why It's Wrong | Fix |
|---|---------|---------|---------------|-----|
| 1 | Diffusing directly on the raw interaction matrix | "Apply DDPM noise to the sparse matrix" | High-dimensional and sparse; computationally unacceptable | Use latent diffusion (LDM) |
| 2 | Forcing ε-prediction into recommendation | "Diffusion recommenders predict noise by default" | Recommendation must recover x₀ and rank on it; x₀ fits better | Use x₀-prediction and output directly |
| 3 | Ignoring the recommendation noise scale | Diffuse all the way to a pure Gaussian before generating | Loses historical preference; generation gets harder | Use scale s to keep part of the signal |
| 4 | Treating classifier-free guidance as more complex | "All guidance needs an extra classifier" | Classifier-free needs no classifier | Distinguish the two types; recommendation usually uses Free |

---

## Chapter Summary

### Quick reference

| Concept | Key Points | Why It Matters |
|---------|-----------|----------------|
| Forward / reverse | q adds noise ↔ p_θ denoises; inverse Markov pair | The core mechanism of diffusion models |
| Latent diffusion | Encode → diffuse → decode; computation drops by (d/d')² | Common in recommendation due to high dimensionality and sparsity |
| Parameterization | Convert between noise and clean predictions | Compare loss weights by step |
| Special designs for recommendation | Noise scale s, mid-way starting point | Preserves personalization and eases generation |
| Condition + guidance | Concatenation / cross-attention; two guidance types | Steer generation with history / text |

### Common questions

**Q1: Why does recommendation prefer latent diffusion over data-space diffusion?**
> A: Interaction vectors in recommendation are high-dimensional and sparse; iterative denoising in the raw space is computationally unacceptable. The latent space is more compact and semantic, integrates easily with CF/GNN, and meets industrial real-time requirements.

**Q2: Why does recommendation often use x₀-prediction?**
> The clean interaction vector gives ranking scores directly. Control the noise schedule and per-step weighting when comparing results.

**Q3: How should the γ of classifier-free guidance be tuned?**
> A: Large γ → better adherence to the condition (strong personalization) but potentially lower generation quality / diversity; small γ → more diverse but less personalized. Balance "relevance vs diversity" according to business needs.

### Connections to Later Chapters

- **1.1 / 5.3** (paradigms and generative models) Diffusion is the "continuous-space denoising" branch of the generative family, complementary to autoregressive generation.
- **10.2** (data augmentation) DiffuASR / Diff-MSR apply this section's foundations to generating pseudo-interactions.
- **10.3** (applications) AsymDiffRec / DMSG apply denoising capability to feature completion and diversity.

---

## Practice Problems

**Problem 10.1.1 — Direct Sampling Formula** 🟢 Easy

Given $\boldsymbol{x}_0$, at step $t$ we have $\bar{\alpha}_t = 0.6$ and sampled noise $\boldsymbol{\epsilon} \sim \mathcal{N}(0,I)$. Write the expression for $\boldsymbol{x}_t$ and state the relative magnitudes of the signal and noise terms. Find the conditional covariance. For random inputs, when does the covariance stay equal to the identity?

<details>
<summary>Show solution</summary>

**Approach:** Apply the reparameterization formula.

$$\boldsymbol{x}_t = \sqrt{\bar{\alpha}_t}\boldsymbol{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon} = \sqrt{0.6}\,\boldsymbol{x}_0 + \sqrt{0.4}\,\boldsymbol{\epsilon}$$

The coefficients are about 0.775 and 0.632. Their sizes alone do not determine the signal in one sample. For fixed $x_0$ only noise varies, giving conditional covariance $0.4I$. For random input independent of noise the total covariance is $0.6\,\mathrm{Cov}(x_0)+0.4I$. This equals $I$ when $\mathrm{Cov}(x_0)=I$.

</details>

---

**Problem 10.1.2 — Choosing the Space** 🟢 Easy

For each scenario below, should you prefer data-space or latent-space diffusion? Briefly justify.
- (a) Denoising 1024×1024 high-resolution images
- (b) Recommendation augmentation on a million-dimensional sparse user-item interaction matrix

<details>
<summary>Show solution</summary>

**Approach:** Judge by dimensionality and efficiency.

- (a) Data-space diffusion (DDPM works directly in pixel space; the classic image setting).
- (b) Latent diffusion (LDM) — diffusing a million-dimensional sparse matrix directly is computationally unacceptable; encode to a low-dimensional latent space first.

**Key points:**
- High-dimensional / sparse → latent space.
- Recommendation almost always uses LDM.

</details>

---

**Problem 10.1.3 — Comparing Parameterizations** 🟡 Medium

At two steps with $\bar\alpha_t=0.8$ and $0.2$, converted predictions have squared reconstruction error 1. Find both squared noise errors. Does this establish that predicting noise destabilizes rankings?

<details>
<summary>Show solution</summary>

The noise errors are $0.8/0.2=4$ and $0.2/0.8=0.25$, a factor of 16 apart. Noise has unit variance per coordinate. The difference comes from time-step weighting. Clean predictions simplify ranking. Test stability across repeated runs with matched data, sampling steps and weighting.

</details>

---

**Problem 10.1.4 — Designing Conditional Guidance** 🔴 Hard

You need to design a conditional diffusion for sequential recommendation: use a Transformer to encode the user history as the condition $\boldsymbol{c}$, guiding diffusion to generate the next item embedding. Write down: ① how the condition is injected into the denoising network (at least two ways); ② the training and inference formulas of classifier-free guidance; ③ whether γ should be larger or smaller if you want "more personalization while accepting slightly lower diversity."

<details>
<summary>Show solution</summary>

**Approach:** Apply this section's conditional generation and guidance.

1. **Injection methods:** direct concatenation $[\boldsymbol{x}_t; \boldsymbol{c}]$; or additive fusion (timestep embedding added into each layer); or the denoising network fuses $\boldsymbol{c}$ via cross-attention in a Transformer.
2. **Classifier-free:** during training, replace $\boldsymbol{c}$ with the empty $\Phi$ with probability $p_u$; at inference $\hat{\boldsymbol{\epsilon}} = (1+\gamma)\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t,\boldsymbol{c}) - \gamma\boldsymbol{\epsilon}_\theta(\boldsymbol{x}_t,t,\Phi)$.
3. **Increase γ** → leans more toward the condition (strong personalization) but slightly lower diversity — matching "more personalization, accept slightly lower diversity."

**Key points:**
- Conditional injection should run through every denoising layer.
- γ is the relevance-vs-diversity knob.

</details>

---

**🏆 Challenge: Arguing About Recommendation Latency**

Diffusion inference requires multi-step iterative denoising, while industrial recommendation often demands sub-second (hundred-millisecond) latency. In 200 words or fewer, argue: for the two use cases "data augmentation (offline)" and "online ranking," is the latency cost of diffusion acceptable in each? Point out one accelerated sampling technique that 10.3 will use.

<details>
<summary>Hint</summary>

Offline data augmentation (e.g., DiffuASR generating prequel sequences) can tolerate multi-step denoising, so latency hardly matters; online ranking with multi-step iteration per request can hardly meet the bar — hence diffusion is mostly used for offline augmentation/generation, and used cautiously online. Acceleration technique: DDIM (deterministic few-step sampling); DMSG in 10.3 uses it to cut steps from over a thousand to 50, reaching millisecond level. This echoes the latency design in 10.3.
</details>
