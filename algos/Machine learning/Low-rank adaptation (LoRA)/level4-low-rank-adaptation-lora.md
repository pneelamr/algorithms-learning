# Low-rank adaptation (LoRA) — Level 4: Undergraduate CS

> **Example problems:** Fine-tuning a language model for a new task, Customizing an image generator to a style, Serving many task-specific adapters on one base model  ·  **Type:** Supervised — parameter-efficient fine-tuning  ·  **Guarantee:** No global-optimum guarantee; trains r·(d+k) parameters per adapted d×k weight instead of d·k; no extra inference latency once the update is merged (W + BA)
> **Used for:** Fine-tuning large pretrained models cheaply by learning a small low-rank update to frozen weights
> **Level 4 of 6** — undergrad: precise statement, the gradients, pseudocode for training / merging / serving, parameter, FLOP and memory counts, hyperparameters, Python, mermaid. See sibling files for other levels.

---

## Problem statement

**Full fine-tuning.** Given pretrained weights Φ₀ of a model P_Φ(y | x) (for a language model, x is a prompt and y a target sequence) and a task dataset 𝒵 = {(xᵢ, yᵢ)}, find

max over Φ of Σ_{(x,y)∈𝒵} Σ_t log P_Φ(y_t | x, y_{<t}),

starting from Φ = Φ₀. Every parameter is trainable, and each task produces a new |Φ₀|-sized checkpoint.

**LoRA (Hu et al. 2021).** Write Φ = Φ₀ + ΔΦ(Θ), where only Θ is trained and |Θ| ≪ |Φ₀|. For each chosen linear layer with frozen weight W₀ ∈ ℝ^(d×k) (output d, input k), replace

h = W₀x  with  h = W₀x + (α/r) · B A x,

where B ∈ ℝ^(d×r), A ∈ ℝ^(r×k), the **rank** r ≪ min(d, k), and α is a constant scale.

- **Initialization:** A random (Gaussian in the paper; Kaiming-uniform in Microsoft's `loralib` reference code for linear layers), **B = 0**, so ΔW = BA = 0 and training starts at the pretrained function.
- **Trainable:** A and B for each adapted layer (optionally biases and the task head). W₀ and all other weights are frozen.
- **Deployment:** merge W = W₀ + (α/r)BA (identical output, zero extra latency), or keep B, A separate to swap tasks.

The paper adapts only attention projections (W_q and W_v by default) and found that spreading a fixed budget over W_q and W_v beat spending it on one matrix type. Later practice, popularized by QLoRA, adapts every linear layer.

## The gradients

Let s = α/r, z = Ax ∈ ℝʳ, and g = ∂ℒ/∂h ∈ ℝᵈ (the gradient flowing back into the layer's output). Then

∂ℒ/∂B = s · g zᵀ,  ∂ℒ/∂A = s · (Bᵀg) xᵀ,  ∂ℒ/∂x = W₀ᵀg + s · Aᵀ(Bᵀg).

- At initialization B = 0, so ∂ℒ/∂A = 0: only B moves on the first step (the Level 3 toy shows this).
- If both A and B started at zero, both gradients would vanish forever. That's why exactly one is zero.
- ∂ℒ/∂W₀ is never formed, but ∂ℒ/∂x still passes *through* W₀, so backpropagation must still run through the whole frozen network.

## Pseudocode

```
LORA_LINEAR_INIT(W₀ ∈ ℝ^(d×k), r, α):
    freeze W₀
    A ← random r × k   (e.g. Kaiming-uniform / Gaussian, small)
    B ← zeros d × r
    s ← α / r
    merged ← false

LORA_LINEAR_FORWARD(x ∈ ℝ^(n×k)):              # n tokens
    if merged: return x W₀ᵀ
    return x W₀ᵀ + s · dropout(x) Aᵀ Bᵀ           # extra cost O(n r (d + k))

MERGE():    W₀ ← W₀ + s · B A;  merged ← true     # one-off O(d k r)
UNMERGE():  W₀ ← W₀ − s · B A;  merged ← false    # exact up to floating-point rounding

FINETUNE(model, targets = {W_q, W_v}, r, α, data):
    for each linear layer whose name matches targets: wrap with LORA_LINEAR
    freeze every parameter except the A, B matrices (and optionally the task head)
    for each minibatch:
        loss ← task loss (e.g. next-token cross-entropy on the answer tokens)
        backprop (activations flow through frozen weights; weight-grads only for A, B)
        AdamW step on {A, B}
    save {A, B} per layer                          # the adapter: megabytes, not gigabytes

SERVE_MULTI_TASK(base W₀, adapters {(B_t, A_t)}):
    either merge the adapter for one task at a time (swap = subtract one ΔW, add another),
    or keep W₀ shared and add s · x A_tᵀ B_tᵀ per request, batching requests that use different adapters
```

## Complexity

For one adapted d × k layer processing n tokens:

| Quantity | Full fine-tuning | LoRA (unmerged) | LoRA (merged, inference) |
|---|---|---|---|
| Trainable parameters | d k | r (d + k) | 0 |
| Forward multiply-adds | n d k | n d k + n r (d + k) | n d k |
| Backward: activation gradient | n d k | n d k + n r (d + k) | — |
| Backward: weight gradient | n d k | n r (d + k) | — |
| Optimizer state (Adam: 2 values per trainable) | 2 d k | 2 r (d + k) | — |

**Training compute.** A dense layer's backward pass is roughly two forward passes (activation gradients + weight gradients). LoRA skips the weight-gradient half for frozen weights, so training costs about two thirds of full fine-tuning's FLOPs per token for the adapted model. The paper measured 43.1 vs 32.5 tokens/s per V100 on GPT-3 175B: a **25% throughput gain**.

**Training memory.** With mixed-precision Adam, full fine-tuning keeps about 16 bytes per parameter (16-bit weights and gradients, 32-bit master weights, two 32-bit Adam moments). LoRA keeps the frozen weights in 16 bits (2 bytes per parameter) plus 16 bytes per *trainable* parameter, plus activations either way.

| Model | Full fine-tuning (weights + grads + Adam) | LoRA, r = 8 on q and v |
|---|---|---|
| 7B parameters (d = 4096, 32 layers) | ≈ 112 GB | ≈ 14 GB frozen weights + 4.2M trainable × 16 B ≈ 0.07 GB |
| GPT-3 175B (reported by the paper) | 1.2 TB | 350 GB |

(Activations, which depend on batch size and sequence length, come on top in both columns.)

**Checkpoint size.** GPT-3 with r = 4 on W_q, W_v across 96 layers: 96 · 2 · 4 · (12,288 + 12,288) = 18,874,368 parameters, about 36 MB in fp16, against 350 GB for a full copy: roughly a 10,000× reduction.

## Correctness intuition

- **Expressivity.** BA ranges over exactly the d × k matrices of rank ≤ r. If the task's best update ΔW* has rank ≤ r, LoRA can represent it. If not, the best LoRA update in Frobenius norm is ΔW*'s truncated SVD (Eckart–Young, as in PCA), and the gap is the tail of ΔW*'s singular values.
- **Generalizes full fine-tuning.** With r = min(d, k) on every layer (and biases trainable), LoRA can represent any update. Increasing r moves it toward full fine-tuning, unlike adapter layers, which converge toward an MLP, or prefix tuning, which can't take long inputs.
- **Safe start.** B = 0 makes the initial model identical to the pretrained one, so the first gradient steps refine instead of fighting a random perturbation.
- **No inference latency.** After merging, the network has exactly the original architecture and cost.
- **Why small r suffices (empirically).** On GPT-3, r = 1 on W_q and W_v already matched larger ranks on WikiSQL and MultiNLI. The learned ΔW correlates with W₀ but amplifies directions that W₀ does *not* emphasize (Level 5). No guarantee says this holds for every task.

## Hyperparameters that matter

- **Rank r:** 4–16 is typical for instruction and style tuning; harder domain shifts (code, math, new languages) benefit from larger r or full fine-tuning.
- **α:** the paper sets α to the first r it tries and doesn't tune it. With Adam, changing α acts much like changing the learning rate. The common heuristic α = 2r (for example r = 8, α = 16) is a convention, not a derived rule. rsLoRA (Kalajdzievski 2023) argues for scaling by α/√r so that larger ranks keep learning.
- **Target modules:** W_q and W_v in the paper. All attention and MLP projections ("all linear layers") is the usual modern default and helps most on harder tasks.
- **Learning rate:** usually larger than for full fine-tuning (for example 1e-4 to 3e-4 vs about 1e-5 for full fine-tuning of LLMs), because the adapter starts at zero and has few parameters. *Typical ranges, not universal values.*

## In Python

```python
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

base = AutoModelForCausalLM.from_pretrained("facebook/opt-125m")
cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                 target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(base, cfg)
model.print_trainable_parameters()
# trainable params: 294,912 || all params: 125,534,208 || trainable%: 0.2349

# ... train `model` with any PyTorch / transformers training loop ...
model.save_pretrained("opt125m-skate-lora")     # writes only the adapter weights
merged = model.merge_and_unload()               # plain model with W0 + (alpha/r) B A baked in
```

The count checks out by hand: OPT-125m has 12 layers of width 768, so 12 layers × 2 matrices × 8 × (768 + 768) = 294,912, on top of 125,239,296 frozen parameters.

**Versions.** Microsoft's `loralib` (the paper's reference implementation, repository created June 2021) reached PyPI as 0.1.0 on Sep 17, 2021. Hugging Face `peft` first appeared on PyPI as 0.0.1 on Jan 19, 2023 (0.1.0 on Feb 10, 2023), and is now the de facto library. Its current `LoraConfig` defaults are r = 8, `lora_alpha` = 8 and `lora_dropout` = 0.0, so pass them explicitly as above. LoRA for Stable Diffusion was popularized from December 2022 by community repositories (for example `cloneofsimo/lora`) and is now built into `diffusers`.

## Control flow

```mermaid
flowchart TD
    A["Pretrained model Φ0"] --> B["Choose target layers (e.g. W_q, W_v), rank r, scale α"]
    B --> C["Freeze all of Φ0"]
    C --> D["For each target W0: add A (random, r × k) and B (zeros, d × r)"]
    D --> E["Forward: h = W0 x + (α/r) B A x"]
    E --> F["Task loss on a minibatch"]
    F --> G["Backward through the frozen network; gradients only for A and B"]
    G --> H["AdamW step on A and B"]
    H --> I{"Converged?"}
    I -- no --> E
    I -- yes --> J{"Deploy how?"}
    J -->|"one task"| K["Merge: W = W0 + (α/r) B A; zero extra latency"]
    J -->|"many tasks"| L["Keep W0 shared; store and swap small adapters per task"]
```

## Where it sits

- **Principal component analysis** supplies the key fact: the best rank-r approximation of a matrix is its truncated SVD (Eckart–Young). LoRA bets that the fine-tuning update is close to low rank; SVD-based initializations (PiSSA, Level 6) start A and B from W₀'s top singular directions.
- **Transformer, GPT, BERT, ViT, CLIP**: LoRA targets their attention and MLP projections; it's the standard way to adapt all of them on modest hardware.
- **Denoising diffusion probabilistic models**: style and character LoRAs for image generators adapt the U-Net or transformer's attention layers.
- **Reinforcement learning from human feedback**, next in this list: LoRA adapters are a common way to run the reward-model and policy fine-tuning stages cheaply.

## One-line summary

LoRA freezes a pretrained weight W₀ and learns a rank-r update (α/r)·BA with B initialized to zero, training r(d + k) instead of dk parameters per layer: about 10,000× fewer trainable parameters and 3× less training memory on GPT-3, with matching quality on the paper's tasks and no inference overhead once the update is merged.
