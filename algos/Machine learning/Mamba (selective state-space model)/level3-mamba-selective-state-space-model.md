# Mamba (selective state-space model) — Level 3: High-school student

> **Example problems:** Long-context language modeling, DNA sequence modeling, Audio waveform modeling  ·  **Type:** Self-supervised / supervised — sequence modeling (state-space architecture)  ·  **Guarantee:** No global-optimum guarantee; O(n) time in sequence length with a fixed-size state per step (parallel scan during training), versus attention's O(n²)
> **Used for:** Linear-time sequence modeling for long contexts, as an alternative to attention
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

A language model reads this message and, at the end, has to produce the code:

> My code is 7 um so anyway code?

That's 8 tokens. We follow **one memory number h** inside one Mamba layer. (A real layer has 1,536 channels of 16 numbers each; Step 5 counts them.) For each token, earlier parts of the network have produced two numbers:

- **x**, the value this token would write into the memory channel;
- **z**, an "importance score" from a small learned layer. Positive means "worth remembering", negative means "filler".

| t | Token | x | z |
|---|---|---|---|
| 1 | My | 1 | −4 |
| 2 | code | 2 | −4 |
| 3 | is | 1 | −4 |
| 4 | 7 | 7 | +4 |
| 5 | um | 2 | −4 |
| 6 | so | 1 | −4 |
| 7 | anyway | 3 | −4 |
| 8 | code? | 2 | −4 |

**Goal:** after token 8, h should still say "7", even though 4 filler tokens came after it.

## The update rule

This is Mamba's selective state-space update with the simplest settings (one memory number, A = −1, B = 1, C = 1):

1. **Step size:** Δ = softplus(z) = ln(1 + e^z). It is always positive: big when z is big, near 0 when z is very negative.
2. **Keep:** keep = e^(−Δ), the fraction of the old memory that survives.
3. **Write:** write = 1 − keep, how strongly this token is written in.
4. **Update:** h_new = keep × h_old + write × x.
5. **Read out:** y = h.

It turns out that write = 1 − e^(−softplus(z)) = 1 / (1 + e^(−z)): the **sigmoid** of z. So the step-size rule is exactly a "gate" that slides between 0 (ignore) and 1 (overwrite). The Mamba paper proves this connection as its Theorem 1.

## Step 1 — Gate values

| z | Δ = ln(1 + e^z) | keep = e^(−Δ) | write = 1 − keep |
|---|---|---|---|
| +4 | 4.018 | 0.018 | **0.982** |
| −4 | 0.018 | 0.982 | **0.018** |

The digit 7 nearly overwrites the memory. Each filler token barely touches it.

## Step 2 — Run the memory token by token

Start with h = 0.

| t | Token | keep | write | h = keep × h_old + write × x |
|---|---|---|---|---|
| 1 | My | 0.982 | 0.018 | 0.018 |
| 2 | code | 0.982 | 0.018 | 0.054 |
| 3 | is | 0.982 | 0.018 | 0.071 |
| 4 | 7 | 0.018 | 0.982 | **6.875** |
| 5 | um | 0.982 | 0.018 | 6.788 |
| 6 | so | 0.982 | 0.018 | 6.684 |
| 7 | anyway | 0.982 | 0.018 | 6.617 |
| 8 | code? | 0.982 | 0.018 | **6.534** |

Two rows in full:

- Token 4: 0.018 × 0.071 + 0.982 × 7 = 0.001 + 6.874 = **6.875**.
- Token 5: 0.982 × 6.875 + 0.018 × 2 = 6.752 + 0.036 = **6.788**.

At the end h = 6.53. Of the possible digits, 7 is by far the closest, and later layers can read it off.

## Step 3 — Compare with fixed rules (no selection)

Older state-space models such as S4 use the **same** keep and write for every token. Try three fixed choices and compare them with Mamba's selective rule:

| t | Token | Fixed write 0.5 | Fixed write 0.018 | Fixed write 0.982 | Selective |
|---|---|---|---|---|---|
| 1 | My | 0.500 | 0.018 | 0.982 | 0.018 |
| 2 | code | 1.250 | 0.054 | 1.982 | 0.054 |
| 3 | is | 1.125 | 0.071 | 1.018 | 0.071 |
| 4 | 7 | 4.062 | 0.195 | 6.892 | 6.875 |
| 5 | um | 3.031 | 0.228 | 2.088 | 6.788 |
| 6 | so | 2.016 | 0.242 | 1.020 | 6.684 |
| 7 | anyway | 2.508 | 0.291 | 2.964 | 6.617 |
| 8 | code? | **2.254** | **0.322** | **2.017** | **6.534** |

- **Write 0.5:** the 7 gets in, then each filler halves it. By the end the memory says "about 2".
- **Write 0.018:** fillers can't smudge anything, but the 7 never got in either.
- **Write 0.982:** the 7 gets in perfectly, then "um" immediately overwrites it.

No single fixed setting can both **write the 7 hard** and **ignore the fillers**, because those need opposite settings at different moments. Choosing the setting per token is what "selective" means. The paper's *selective copying* task tests exactly this: a layer of the fixed kind (S4) scored 18.3%, and the same architecture with the selective layer scored 97.0%.

## Step 4 — The parallel scan: same answer, computed as a tree

Token by token is fine for generating text, but training wants to process all tokens at once. Write each token as a pair **(keep, add)**, where add = write × x:

(0.982, 0.018), (0.982, 0.036), (0.982, 0.018), (0.018, 6.874), (0.982, 0.036), (0.982, 0.018), (0.982, 0.054), (0.982, 0.036)

"Apply p₁, then p₂" is itself one pair:

**(k₂, a₂) after (k₁, a₁) = (k₂ × k₁, k₂ × a₁ + a₂)**

Because this combining rule can be grouped any way you like (it is *associative*), neighbours can be combined in parallel:

- **Round 1** (4 combinations at once): (0.964, 0.054), (0.018, 6.874), (0.964, 0.053), (0.964, 0.089)
- **Round 2** (2 at once): (0.017, 6.875), (0.930, 0.140)
- **Round 3**: (0.016, 6.534)

Starting from h = 0: h₈ = 0.016 × 0 + 6.534 = **6.534**, exactly the step-by-step answer. 8 tokens took 3 rounds; a million tokens take 20, because 2²⁰ ≈ 1,000,000. Getting *every* intermediate memory, not just the last, takes about twice as many rounds. That is how Mamba trains in parallel on a GPU even though it's a recurrence.

## Step 5 — Why a fixed-size memory matters

The real **Mamba-130M** model has 24 layers, each with 1,536 channels, each holding 16 numbers:

**24 × 1,536 × 16 = 589,824 numbers**, the same at word 10 as at word 1,000,000 (plus a short buffer of the last few inputs for its width-4 sliding window).

A Transformer of similar size (125M parameters: 12 layers of width 768) stores a key and a value for every earlier word in every layer:

| Words so far | Transformer notes (2 × 12 × 768 per word) | Mamba-130M state |
|---|---|---|
| 1 | 18,432 | 589,824 |
| 32 | 589,824 | 589,824 |
| 1,000 | 18,432,000 | 589,824 |
| 100,000 | 1,843,200,000 | 589,824 |

The Transformer's notes overtake Mamba's state after just 32 words and keep growing. Each new word's work grows the same way: the Transformer compares against all stored words, while Mamba updates a fixed-size memory.

## Why it works

- **Fade-then-add is a weighted average.** Each memory value is a mix of past x values, and the gates decide each one's weight. A token with a large gate value dominates; a token with a tiny one barely counts.
- **The gate is the step size.** A large Δ says "jump forward in time and forget what came before"; a tiny Δ says "almost no time passed, keep everything". The paper describes Δ this way: large Δ resets the state and focuses on the current input, small Δ keeps the state and ignores it.
- **More than one number.** Each channel really holds 16 numbers, each fading at its own base speed. In the real model **B** and **C** are also computed from the token, so a token also chooses *where* in the 16 numbers to write and *what* to read out.
- **Associativity buys parallelism.** Because the update is "multiply, then add", pairs combine in any grouping, so training doesn't have to wait for one token after another.

## Where it can go wrong

- **It decides at write time.** If the model had given "7" a score of −4, the 7 would be lost (the 0.018 column ends at 0.32). Mamba can't go back and re-read the token later; a Transformer can.
- **Slow leaks add up.** Keep = 0.982 sounds safe, but after 100 filler tokens 6.875 × 0.982¹⁰⁰ ≈ **1.12** (ignoring the bits the fillers add). The model has to push filler scores much lower: with z = −8, keep = 0.99966 and the memory is still 6.65 after 100 fillers.
- **Fixed capacity.** One number can hold one code. The whole Mamba-130M state is 589,824 numbers (24,576 per layer), which is a lot, but it can't store a 100,000-word document word for word. Tasks that need exact recall of many earlier details are where Transformers, or hybrids that add a few attention layers, still win.
