# Reinforcement learning from human feedback (RLHF) — Level 4: Undergraduate CS

> **Example problems:** Making a chatbot helpful and harmless (InstructGPT), Summarization tuned to human judgments, Teaching a simulated robot a backflip from comparisons  ·  **Type:** Reinforcement learning — preference-based reward learning  ·  **Guarantee:** No global-optimum guarantee; a Bradley–Terry reward model fit by logistic loss, then KL-regularized policy optimization (usually PPO); over-optimizing the learned reward is a known failure (Gao et al. 2023)
> **Used for:** Aligning a model's behavior with human preferences when the goal is hard to write down as a reward
> **Level 4 of 6** — undergrad: the three-stage pipeline stated precisely, reward-model loss, KL-regularized objective, pseudocode, Big-O, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Given:**

- a pretrained autoregressive language model π_pre, which defines π(y | x) = Πₜ π(yₜ | x, y<ₜ) over responses y = (y₁, …, y_T) to a prompt x;
- a distribution D of prompts;
- human labelers who can (a) write demonstration responses and (b) say which of two (or rank which of K) responses to the same prompt they prefer.

**Find:** a policy π_θ whose responses humans prefer, while staying close enough to the starting model that it keeps its language ability.

RLHF, in the form standardized by Ziegler et al. (2019), Stiennon et al. (2020) and InstructGPT (Ouyang et al. 2022), solves this in three stages.

**Stage 1 — Supervised fine-tuning (SFT).** Maximize Σ log π(y | x) on labeler demonstrations (x, y). Call the result π_ref (also written π_SFT). It is both the starting point and the anchor for stage 3.

**Stage 2 — Reward model (RM).** Collect a comparison dataset of triples (x, y_w, y_l), where y_w was preferred to y_l. Model preferences with **Bradley–Terry** (1952):

P(y_w ≻ y_l | x) = σ(r_φ(x, y_w) − r_φ(x, y_l)),  σ(z) = 1/(1 + e^−z)

and fit r_φ, a copy of the SFT network whose unembedding layer is replaced by a scalar head, by minimizing the negative log-likelihood

L_RM(φ) = −E_(x, y_w, y_l) [ log σ(r_φ(x, y_w) − r_φ(x, y_l)) ].

This is logistic regression on reward differences. When a labeler ranks K responses, all C(K, 2) pairs go into the same batch element. InstructGPT used K = 4 to 9 and found that shuffling the correlated pairs across batches made the RM overfit within one epoch.

**Stage 3 — KL-regularized RL.** Maximize

J(θ) = E_{x∼D, y∼π_θ(·|x)} [ r_φ(x, y) − β · log( π_θ(y | x) / π_ref(y | x) ) ]

whose second term, averaged over y, is β · KL(π_θ(·|x) ‖ π_ref(·|x)). InstructGPT's "PPO-ptx" adds γ · E_{x∼D_pretrain}[log π_θ(x)] to limit regressions on public benchmarks, with **β = 0.02** and **γ = 27.8**.

## The RL problem as a token-level MDP

- **State** sₜ = (x, y<ₜ), the prompt plus the tokens generated so far.
- **Action** aₜ = yₜ, the next token, drawn from the vocabulary.
- **Transition:** deterministic; append the token.
- **Reward:** the sequence log-ratio is a sum over tokens, so the KL term splits into a per-token penalty:

  Rₜ = −β · [log π_θ(yₜ | sₜ) − log π_ref(yₜ | sₜ)]  for t < T,  R_T = r_φ(x, y) − β · [log π_θ(y_T | s_T) − log π_ref(y_T | s_T)].

- **Optimizer:** PPO with a learned value function and GAE. InstructGPT applied no discount (γ_GAE = 1), used clip ratio 0.2 and initialized the value function from the reward model.

## Correctness intuition

1. **The RM step is a well-posed estimation problem.** For fixed features, the Bradley–Terry log-likelihood is concave in the scores, so the fit has no spurious local optima. Rewards are only identified **up to a constant per prompt**: adding c(x) to every response's score changes no probability. InstructGPT fixes the constant by shifting the RM so that labeler demonstrations score 0 on average.
2. **The RL step has a known target.** For each prompt, the maximizer of E_π[r] − β KL(π ‖ π_ref) is

   π*(y | x) = π_ref(y | x) · exp(r(x, y)/β) / Z(x),

   the "exponential tilt" Level 3 computed by hand (proof at Level 5). PPO approximates it by sampling, because Z(x) sums over every possible response and can't be computed.
3. **β trades reward against trust.** β → ∞ returns π_ref; β → 0 approaches the RM's argmax. The RM is only accurate near the responses it was trained on, so the KL term doubles as a **soft trust region around the RM's training distribution**.
4. **No guarantee about humans.** Every step optimizes a proxy. Gao et al. (2023) found that the "gold" score first rises with KL and then falls (reward over-optimization), so practitioners stop early, tune β, or refresh the RM with new comparisons.

## Pseudocode

```
RLHF(π_pre, prompts D, labelers, β, γ_ptx):
    # Stage 1: SFT
    demos ← labelers write responses to prompts from D
    π_ref ← fine-tune π_pre to maximize Σ log π(y | x) on demos

    # Stage 2: reward model
    for each prompt x in a fresh sample from D:
        y_1..y_K ← sample K responses (from π_ref or other models)
        ranking ← labeler ranks y_1..y_K               # gives C(K,2) pairs (y_w, y_l)
    r_φ ← π_ref with a scalar head
    minimize −Σ log σ(r_φ(x, y_w) − r_φ(x, y_l))  for one epoch      # more epochs overfit
    shift r_φ so that demonstrations average 0

    # Stage 3: RL with PPO
    π_θ ← π_ref;  V_ψ ← r_φ                             # value initialized from the RM
    repeat for N iterations:
        X ← batch of prompts from D
        Y ← sample y ∼ π_θ(·|x) for each x ∈ X         # rollouts (temperature 1)
        for each (x, y), each token t:
            kl_t ← log π_θ(y_t | s_t) − log π_ref(y_t | s_t)
            R_t  ← −β · kl_t  (+ r_φ(x, y) at t = T)
        A_t ← GAE(R, V_ψ)                               # advantages
        for a few minibatch epochs:
            update θ with the PPO clipped surrogate on (s_t, y_t, A_t)
            update ψ by regressing V_ψ(s_t) on returns
            if γ_ptx > 0: add γ_ptx · ∇ log π_θ(pretraining text) to θ's gradient
    return π_θ
```

## Complexity

Let P be the policy's parameter count, T the response length, B the prompts per RL batch, E the PPO epochs per batch, and M the number of comparisons. Training costs about 6P FLOPs per token for a forward plus backward pass, and inference about 2P.

| Stage | Time (FLOPs) | Wall-clock bottleneck | Memory |
|---|---|---|---|
| SFT | O(P · tokens of demos) | Standard fine-tuning | 1 trained model |
| RM training | O(P_RM · T · K) per ranked prompt, covering C(K, 2) pairs | Cheap relative to pretraining | 1 trained model |
| RL rollouts | O(B · T · P) per iteration | **T sequential decoding steps** | Policy + KV cache |
| Scoring | O(B · T · (P_ref + P_RM + P_V)) | One forward pass each | 3 frozen or extra models |
| PPO update | O(E · B · T · (P + P_V)) | Backward passes | 2 trained models with optimizer state |
| Labels | M human comparisons | **Human time and money** | — |

So one RL iteration costs O(B · T · (P + P_ref + P_RM + P_V)) for a constant number of PPO epochs, and generation usually dominates wall-clock time because it can't be parallelized across the T positions. Memory is the real constraint: **four networks** (policy, reference, reward, value) are resident, and the two trained ones need optimizer state. A common rule of thumb is about 16 bytes per trained parameter for Adam in mixed precision, versus 2 bytes per frozen one. That is why LoRA, a shared backbone for policy and value, and critic-free variants (Level 6) are popular.

For scale: InstructGPT's SFT set had about 13k prompts, the RM set 33k and the PPO set 31k. RL ran for 256k episodes with batch size 512, and a single 6B RM and 6B value function served policies of 1.3B, 6B and 175B parameters.

## Guarantees

- **Stage 2:** maximum-likelihood fitting of a well-specified Bradley–Terry model is consistent. Real preferences are noisy, intransitive and heterogeneous, so the RM is a proxy. InstructGPT's RM predicted held-out labelers' choices with about 72% accuracy, close to the 73% at which labelers agreed with each other.
- **Stage 3:** PPO inherits no global guarantee (see the PPO entry). The KL term makes the target π* unique and well defined, but whether PPO reaches it depends on optimization.
- **End to end:** none. The method improves human preference ratings empirically. InstructGPT's 1.3B PPO-ptx model was preferred to the 175B GPT-3, and 175B InstructGPT outputs were preferred to 175B GPT-3 outputs 85 ± 3% of the time.

## In Python

The reward-model loss and the KL-shaped token rewards are a few lines of PyTorch:

```python
import torch
import torch.nn.functional as F

def reward_model_loss(r_chosen, r_rejected):
    # Bradley–Terry negative log-likelihood, averaged over comparison pairs
    return -F.logsigmoid(r_chosen - r_rejected).mean()

def shaped_token_rewards(logp_policy, logp_ref, rm_score, beta=0.02):
    # logp_*: shape (T,), log-probs of the sampled tokens under each model
    rewards = -beta * (logp_policy - logp_ref)   # per-token KL penalty
    rewards[-1] = rewards[-1] + rm_score          # sequence score arrives at the last token
    return rewards                                # feed to GAE + PPO
```

Hugging Face's TRL library packages stage 2 (this is its own docstring example):

```python
from datasets import load_dataset
from trl import RewardTrainer

dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")  # chosen / rejected pairs
trainer = RewardTrainer(model="Qwen/Qwen2.5-0.5B-Instruct", train_dataset=dataset)
trainer.train()   # loss: -logsigmoid(r_chosen - r_rejected), plus an optional margin
```

**Versions.** TRL first reached PyPI as 0.0.1 on Mar 30, 2020, and as 0.1.0 on May 15, 2022. In the current release, **1.19.0 (Nov 25, 2026)**, the stable trainers include `RewardTrainer`, `DPOTrainer`, `KTOTrainer`, `RLOOTrainer` and `GRPOTrainer`, and the wheel contains **no PPO trainer**. The field has largely moved stage 3 to critic-free methods. Their default KL coefficients in that release are β = 0.1 for DPO, β = 0.05 for RLOO, and **β = 0.0 for GRPO**, which drops the KL term entirely unless you set it.

## Control flow

```mermaid
flowchart TD
    A["Pretrained LM"] --> B["Stage 1: SFT on labeler demonstrations"]
    B --> C["π_ref (frozen copy kept)"]
    C --> D["Sample K responses per prompt"]
    D --> E["Labelers rank responses: C(K,2) pairs"]
    E --> F["Stage 2: fit reward model with -log σ(r_w - r_l)"]
    F --> G["Stage 3: π_θ = π_ref, value V = reward model"]
    G --> H["Sample responses y ~ π_θ for a batch of prompts"]
    H --> I["Token rewards: -β·log(π_θ/π_ref), plus RM score at the end"]
    I --> J["GAE advantages, PPO clipped update of π_θ and V"]
    J --> K{"Human eval still improving and KL budget left?"}
    K -- yes --> H
    K -- no --> L{"Signs of reward hacking?"}
    L -- yes --> M["Collect new comparisons on current policy, refit RM"]
    M --> G
    L -- no --> N["Aligned policy π_θ"]
```

## Where it sits

- **In this registry:** *Proximal policy optimization (PPO)* is the classic stage 3 optimizer. *Logistic regression* is the stage 2 loss (Bradley–Terry on differences). The policy is a *GPT*-style *Transformer*, and *LoRA* is commonly used to fit the trained copies in memory.
- **Earlier ideas:** preference-based RL (learning rewards from rankings rather than numbers) and inverse RL (learning rewards from demonstrations).
- **Successors:** DPO and its relatives skip stages 2–3 and fit the policy to comparisons directly. RLAIF replaces human labelers with an AI judge following written principles. RL from verifiable rewards swaps the RM for a checker (unit tests, exact answers). Level 6 covers them.

## One-line summary

RLHF turns pairwise human preferences into a scalar reward with a Bradley–Terry model, then fine-tunes a language model by RL to maximize that reward minus β × KL to its supervised starting point. The KL keeps the policy where the learned reward can be trusted, but nothing stops a strong optimizer from exploiting the reward model's errors.
