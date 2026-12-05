# Contrastive language–image pre-training (CLIP) — Level 3: High-school student

> **Example problems:** Zero-shot image classification, Text-to-image search, Guiding and filtering image generators  ·  **Type:** Self-supervised — contrastive representation learning (image–text)  ·  **Guarantee:** No global-optimum guarantee; the symmetric InfoNCE loss over a batch of N pairs costs O(N²·d), and log N minus the loss lower-bounds the image–text mutual information (van den Oord et al. 2018)
> **Used for:** Learning a shared embedding space for images and text from captioned images, enabling zero-shot classification and search
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

One training round with a batch of **3 photo–caption pairs**:

| Pair | Photo | Caption |
|---|---|---|
| 1 | a dog | "a dog catching a frisbee" |
| 2 | a cat | "a cat asleep on a sofa" |
| 3 | a car | "a red car parked on a street" |

CLIP's **image encoder** turns each photo into an arrow (a list of numbers), and its **text encoder** turns each caption into an arrow of the same length. Real CLIP arrows have 512 or 768 numbers; ours have **3**, so we can do the arithmetic by hand. Think of the first number as "animal-ness", the second as "dog (+) vs cat (−)" and the third as "vehicle-ness". The encoders are partly trained, so the arrows are roughly right but not yet sharp:

| | Photo arrow | Caption arrow |
|---|---|---|
| Pair 1 (dog) | (0.8, 0.3, 0.2) | (0.6, 0.4, 0.3) |
| Pair 2 (cat) | (0.7, −0.2, 0.3) | (0.7, −0.1, 0.4) |
| Pair 3 (car) | (0.3, 0.1, 0.9) | (0.4, 0.0, 0.8) |

**Goal of the round:** every photo should pick out its own caption, and every caption its own photo.

## Step 1 — Make every arrow length 1

Only the *direction* of an arrow should matter, so divide each arrow by its length. For the dog photo: length = √(0.8² + 0.3² + 0.2²) = √0.77 = 0.877, so the unit arrow is (0.912, 0.342, 0.228).

| | Photo unit arrow | Caption unit arrow |
|---|---|---|
| Pair 1 (dog) | (0.912, 0.342, 0.228) | (0.768, 0.512, 0.384) |
| Pair 2 (cat) | (0.889, −0.254, 0.381) | (0.862, −0.123, 0.492) |
| Pair 3 (car) | (0.314, 0.105, 0.943) | (0.447, 0.000, 0.894) |

## Step 2 — Compare every photo with every caption

For unit arrows, the dot product (multiply matching numbers, add) is the **cosine similarity**: 1 means "same direction", 0 means "unrelated". Dog photo vs dog caption: 0.912 × 0.768 + 0.342 × 0.512 + 0.228 × 0.384 = **0.963**.

| Photo ↓ vs caption → | dog caption | cat caption | car caption |
|---|---|---|---|
| dog photo | **0.963** | 0.856 | 0.612 |
| cat photo | 0.699 | **0.985** | 0.738 |
| car photo | 0.658 | 0.723 | **0.984** |

The correct pairs (the diagonal) win every row and every column, but not by much. The dog photo vs the cat caption scores 0.856: both are furry pets. That's a **hard negative**, a wrong answer that looks a lot like the right one.

## Step 3 — Sharpen with the temperature

Similarities between −1 and 1 are too close together to make confident choices, so CLIP multiplies them all by a learned **sharpness** number (written 1/τ, where τ is the "temperature"). CLIP starts it at 1/0.07 ≈ 14.3 and caps it at 100. We'll use **10**:

| Photo ↓ vs caption → | dog caption | cat caption | car caption |
|---|---|---|---|
| dog photo | 9.63 | 8.56 | 6.12 |
| cat photo | 6.99 | 9.85 | 7.38 |
| car photo | 6.58 | 7.23 | 9.84 |

## Step 4 — Two matching quizzes

**Quiz A, photo → caption:** for each photo, **softmax** its row to get "which caption is mine?" probabilities. Dog photo, worked out (subtracting the largest score first keeps the numbers small and doesn't change the answer):

- scores minus 9.63: 0, −1.07, −3.51
- e to each: 1, 0.342, 0.030; total 1.372
- divide by the total: **0.729**, 0.249, 0.022

**Quiz B, caption → photo:** the same, down each column: "which photo is mine?"

| Quiz A: photo picks caption | dog caption | cat caption | car caption |
|---|---|---|---|
| dog photo | **0.729** | 0.249 | 0.022 |
| cat photo | 0.050 | **0.875** | 0.074 |
| car photo | 0.034 | 0.066 | **0.900** |

| Quiz B: caption picks photo | dog photo | cat photo | car photo |
|---|---|---|---|
| dog caption | **0.894** | 0.064 | 0.042 |
| cat caption | 0.204 | **0.742** | 0.054 |
| car caption | 0.022 | 0.077 | **0.901** |

## Step 5 — The loss: how surprised were we?

For each quiz question, the penalty is **−log(probability given to the right answer)**: 0 if it was 100% sure and right, large if it gave the right answer a small chance.

- Quiz A: −log 0.729 = 0.316, −log 0.875 = 0.133, −log 0.900 = 0.105. Average **0.185**.
- Quiz B: −log 0.894 = 0.112, −log 0.742 = 0.298, −log 0.901 = 0.104. Average **0.171**.
- **CLIP's loss = the average of the two quizzes = 0.178.**

For comparison, guessing at random (1/3 each) would give −log(1/3) = **1.099**, and perfect matching gives **0**.

## Step 6 — Which way does training push?

For every one of the 9 scores, the loss tells us whether raising it would help. The push on a score is (Quiz A probability − target) + (Quiz B probability − target), divided by 6, where the target is 1 for a correct pair and 0 otherwise. Negative means "raise this score", positive means "lower it":

| Push on score | dog caption | cat caption | car caption |
|---|---|---|---|
| dog photo | **−0.063** (raise) | **+0.076** (lower) | +0.007 |
| cat photo | +0.019 | −0.064 (raise) | +0.025 |
| car photo | +0.013 | +0.020 | −0.033 (raise) |

The biggest push of all is to **lower** dog photo vs cat caption: the hard negative. Easy negatives such as dog photo vs car caption (+0.007) barely matter. Contrastive learning spends its effort where the confusion is.

## Step 7 — One step of learning

Real training adjusts the millions of weights inside both encoders. To see the effect, pretend we can move the dog photo's arrow directly. Its downhill direction works out to subtracting (0.200, −0.415, 0.195), a deliberately big step for illustration:

(0.912, 0.342, 0.228) − (0.200, −0.415, 0.195) = (0.712, 0.757, 0.033), rescaled to length 1: **(0.685, 0.728, 0.032)**.

The second number ("dog vs cat") grew: the photo now looks more *doggy*.

| Dog photo vs | dog caption | cat caption | car caption | Quiz A: right answer | Batch loss |
|---|---|---|---|---|---|
| Before | 0.963 | 0.856 | 0.612 | 0.729 | 0.178 |
| After | 0.911 | 0.516 | 0.334 | **0.978** | **0.101** |

Surprise: similarity with its *own* caption went **down** (0.963 → 0.911), yet the loss fell, because the gap to the wrong caption grew from 0.107 to 0.395. **Contrastive learning cares about gaps, not about absolute similarity.**

## Step 8 — Zero-shot: classify a photo it was never trained on

A new photo of a dog in a park gives the unit arrow (0.861, 0.506, 0.051). We want to pick one of four labels, so we write one sentence per label and encode each:

| Prompt | Unit arrow | Cosine with photo | Probability, sharpness 10 | Probability, sharpness 100 |
|---|---|---|---|---|
| "a photo of a dog" | (0.777, 0.621, 0.104) | **0.988** | **81.2%** | **99.99997%** |
| "a photo of a bird" | (0.845, 0.169, 0.507) | 0.839 | 18.2% | 0.00003% |
| "a photo of a cat" | (0.870, −0.490, 0.054) | 0.504 | 0.6% | ≈ 0 |
| "a photo of a car" | (0.156, 0.052, 0.986) | 0.210 | 0.03% | ≈ 0 |

No dog-labelled training photos were needed: the text encoder **wrote the classifier**. A fully trained CLIP has sharpness 100, which turns a cosine gap of 0.15 into near certainty. Two practical lessons from the CLIP paper:

- The template "A photo of a {label}." beat the bare label by **1.3 points** on ImageNet, because internet captions are rarely single words.
- Averaging the text arrows of **80** templates ("a photo of a big {label}", "a drawing of a {label}", …) added another **3.5 points**: almost 5 in total.

## Step 9 — Why the batches are so big

Random guessing in a batch of N costs log N: 1.099 for N = 3, but **10.40** for CLIP's N = 32,768. There's a guarantee behind this: **log N − loss** is a lower bound on how much a photo tells you about its caption (their *mutual information*, measured in nats). Our batch scores 1.099 − 0.178 = **0.92**, and no model could ever score above 1.099 with only 3 pairs. A bigger batch is a harder quiz with more wrong answers to rule out, so there's more to learn from each round.

| | Our toy | CLIP ViT-L/14 (the paper's best model) |
|---|---|---|
| Arrow length | 3 | 768 |
| Pairs per batch | 3 | 32,768 |
| Similarities per batch | 9 | 1,073,741,824 |
| Training pairs | 3 | 400 million, 32 passes |
| Sharpness | fixed at 10 | learned, starts ≈ 14.3, capped at 100 |
| ImageNet zero-shot top-1 | — | **76.2%** (with an extra epoch at 336 × 336) |

## Why it works

- **A shared space.** Both encoders map into the same arrow space, so a photo and a sentence can be compared directly.
- **Gaps, not absolutes** (Step 7). Each round teaches "this caption fits better than those 32,767 others", which forces the arrows to encode whatever distinguishes images: objects, styles, scenes, even text in the image.
- **Hard negatives teach details** (Step 6). The more similar a wrong caption is, the bigger the push.
- **Matching is easier than writing.** The CLIP team first tried predicting the exact caption words. Predicting a bag of words was **3×** more efficient than that, and switching to "which caption is it?" was another **4×** more efficient.
- **The text side is a classifier factory** (Step 8). Any list of label sentences becomes a classifier, with no retraining.

## Where it can go wrong

- **Words in the picture.** CLIP learned to read, so a handwritten label "iPod" on an apple can flip its answer (Goh et al. 2021).
- **One word, two meanings.** ImageNet contains both "crane" the bird and "crane" the machine, and the Oxford Pets dataset has "boxer" the dog breed; templates such as "a photo of a {label}, a type of pet" help.
- **Counting and fine detail.** CLIP is weak at counting objects and at telling apart closely related aircraft or flower species. It scored only **88%** on handwritten digits (MNIST), worse than a simple classifier on raw pixels.
- **False negatives in a batch.** If two dog photos with similar captions land in the same batch, the loss pushes them apart even though both captions fit both photos.
- **Inherited bias.** 400 million web captions carry stereotypes; CLIP's own paper documents biased classifications of people.
- **Temperature.** Too sharp too early makes training unstable, which is why CLIP caps the sharpness at 100.
- **Hand-picked numbers.** Every arrow above was chosen for readable arithmetic; real CLIP arrows come out of two large Transformers and have hundreds of numbers each.
