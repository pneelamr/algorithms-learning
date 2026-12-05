# Vision Transformer (ViT) — Level 3: High-school student

> **Example problems:** Image classification (ImageNet), Medical image classification, Backbone for detection and segmentation  ·  **Type:** Supervised — image classification (transformer architecture)  ·  **Guarantee:** No global-optimum guarantee; attention costs O(N²·d) for N = HW/P² patches; weaker built-in assumptions than CNNs, so it needs large-scale pretraining to match them (Dosovitskiy et al. 2021)
> **Used for:** Applying a standard transformer to images by treating fixed-size patches as tokens
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

ImageNet photos are 224 × 224 pixels in colour, with 1,000 possible labels. That doesn't fit on a page, so we shrink everything: **4 × 4 greyscale thumbnails** and **2 labels**. The labels are two real ImageNet classes, **"flagpole"** (a tall thing) and **"balance beam"** (a wide thing). A pixel is 1 where the object is and 0 for background.

```
Picture A (flagpole)      Picture B (balance beam)
  1 1 0 0                   1 1 1 1
  1 1 0 0                   1 1 1 1
  1 1 0 0                   0 0 0 0
  1 1 0 0                   0 0 0 0
```

We'll run both pictures through a one-layer ViT whose learned numbers we write down by hand. In a real ViT, training finds these numbers; Level 2 describes that loop.

## Step 1 — Cut the picture into patches

Use **2 × 2 patches**, so the 4 × 4 picture becomes a 2 × 2 grid of **4 patches**, numbered in reading order. Each patch is flattened into a list of its 4 pixels (top-left, top-right, bottom-left, bottom-right).

| Patch | Where | Picture A pixels | Picture B pixels |
|---|---|---|---|
| 1 | top-left | 1, 1, 1, 1 | 1, 1, 1, 1 |
| 2 | top-right | 0, 0, 0, 0 | 1, 1, 1, 1 |
| 3 | bottom-left | 1, 1, 1, 1 | 0, 0, 0, 0 |
| 4 | bottom-right | 0, 0, 0, 0 | 0, 0, 0, 0 |

Look closely: **both pictures are made of exactly the same pieces**, two full patches and two empty ones. Only the arrangement differs. Keep that in mind for Step 8.

## Step 2 — Turn each patch into a token

The **patch embedding** is a learned table that turns each 4-pixel list into a **token** of 3 numbers. Ours is simple: every pixel adds 0.5 to the first number ("how much object is here") and nothing to the other two.

- A full patch: 4 × 0.5 = 2, so its token is **(2, 0, 0)**.
- An empty patch: **(0, 0, 0)**.

## Step 3 — Add position tags

Each patch position gets its own learned **position embedding**, which is added to the token. In ours, the second number means left (−1) or right (+1), and the third means top (+1) or bottom (−1):

| Position | Tag | Picture A token (content + tag) | Picture B token (content + tag) |
|---|---|---|---|
| 1 top-left | (0, −1, +1) | (2, −1, +1) | (2, −1, +1) |
| 2 top-right | (0, +1, +1) | (0, +1, +1) | (2, +1, +1) |
| 3 bottom-left | (0, −1, −1) | (2, −1, −1) | (0, −1, −1) |
| 4 bottom-right | (0, +1, −1) | (0, +1, −1) | (0, +1, −1) |

A real ViT learns its tags from scratch, spread over hundreds of numbers. The original paper found that after training, nearby patches end up with similar tags, and the tags line up by row and column, much like ours.

## Step 4 — Add the class token

Put one extra token at the front: the **class token**, the "reporter" whose final state will be read out. Ours starts as **(0, 0, 0)**. The sequence now has 5 tokens.

## Step 5 — Attention: the class token looks for the object

The class token asks a question, its **query**, which we set to **(1, 0, 0)**: "where is the object?" Each token's **key** (its answer) is just the token itself. The score is the dot product divided by √3 ≈ 1.732, because tokens have 3 numbers (the Transformer page, Level 3, explains the scaling):

- a full patch: (1 × 2 + 0 + 0) / 1.732 = **1.155**
- an empty patch or the class token: **0**

**Softmax** turns scores into weights that add up to 1: raise e ≈ 2.718 to each score, then divide by the total.

| Token | Score | e^score | Weight |
|---|---|---|---|
| each full patch (two of them) | 1.155 | 3.173 | **0.340** |
| each other token (three of them) | 0 | 1.000 | 0.107 |
| Total | | 9.346 | 1.000 |

The class token spends 68% of its attention on the two object patches. The weights are the same for both pictures; only *which* positions get them differs.

## Step 6 — Mix: what does the class token learn?

The class token's new state is the weighted average of every token's **value** (again, just the token itself).

**Picture A:** 0.340 × (2, −1, +1) + 0.340 × (2, −1, −1) + 0.107 × (0, +1, +1) + 0.107 × (0, +1, −1) + 0.107 × (0, 0, 0) = **(1.358, −0.465, 0.000)**

**Picture B:** 0.340 × (2, −1, +1) + 0.340 × (2, +1, +1) + 0.107 × (0, −1, −1) + 0.107 × (0, +1, −1) + 0.107 × (0, 0, 0) = **(1.358, 0.000, +0.465)**

Read the last two numbers:

- **A:** strongly *left* (−0.465), and top and bottom cancel out (0). The object fills a column: it's tall.
- **B:** left and right cancel out (0), strongly *top* (+0.465). The object fills a row: it's wide.

## Step 7 — Think, then answer

Each layer ends with a small two-layer network (an **MLP**) applied to every token. Ours uses a "bend" called ReLU (keep a number if it's positive, otherwise make it 0) to measure how lopsided the object is, regardless of direction:

- left/right lopsidedness = ReLU(x) + ReLU(−x), where x is the second number;
- top/bottom lopsidedness = the same for the third number.

| Picture | Left/right lopsided | Top/bottom lopsided |
|---|---|---|
| A | 0.465 | 0 |
| B | 0 | 0.465 |

The **classification head** scores each label. Ours uses: flagpole score = 2 × (left/right − top/bottom), and balance-beam score = the negative of that.

| Picture | Flagpole score | Beam score | P(flagpole) | P(balance beam) |
|---|---|---|---|---|
| A | +0.93 | −0.93 | **86.5%** | 13.5% |
| B | −0.93 | +0.93 | 13.5% | **86.5%** |

Both are classified correctly. The bend matters: a flagpole on the *right* half gives a class-token state of (1.358, +0.465, 0.000), the same lopsidedness, and the same 86.5% flagpole. Without it, a straight-line head could only learn "object on the left", not "object in one column". (ViT uses a smooth cousin of ReLU called GELU.)

## Step 8 — Take away the position tags

Run the same model with all tags set to (0, 0, 0). Now both pictures produce the same five tokens, (0, 0, 0), (2, 0, 0), (2, 0, 0), (0, 0, 0) and (0, 0, 0), only listed in a different order. Attention doesn't care about order, so:

- both class-token states are **(1.358, 0, 0)**;
- both lopsidedness values are 0, both scores are 0;
- both pictures get **50% flagpole, 50% balance beam**.

Without position tags, a ViT sees a **bag of patches** and literally cannot tell a tall object from a wide one built from the same pieces. In real photos the damage is smaller, because a patch of fur or sky already says a lot by itself. The original paper's measurement: removing position embeddings cut a quick 5-example-per-class ImageNet test from **64.2%** to **61.4%**.

## Step 9 — Scale it up to ImageNet

| | Our toy | ViT-B/16 (the "Base" model, 16-pixel patches) |
|---|---|---|
| Image | 4 × 4 grey | 224 × 224 colour |
| Patch | 2 × 2 | 16 × 16 |
| Number of patches | 4 | 14 × 14 = **196** |
| Numbers per flattened patch | 4 | 16 × 16 × 3 = 768 |
| Token size | 3 | 768 |
| Tokens including class token | 5 | 197 |
| Layers, attention heads per layer | 1, 1 | 12, 12 |
| Labels | 2 | 1,000 |
| Adjustable numbers | a few dozen | **86.6 million** |

Why patches instead of pixels? Each attention head in each layer computes one score per *pair* of tokens.

- With 197 tokens: 197² = **38,809** scores per head per layer, about 5.6 million over all 12 layers × 12 heads.
- With every pixel as a token: 50,176² ≈ **2.5 billion** per head per layer, about **65,000 times** more.

The patch size is a dial. Halving it quadruples the number of tokens and multiplies the attention work by about 16:

| Patch width | Patches | Scores per head per layer |
|---|---|---|
| 32 | 49 | 2,500 |
| 16 | 196 | 38,809 |
| 14 | 256 | 66,049 |
| 8 | 784 | 616,225 |

## Step 10 — Why ViT needs so much data

The original paper (Dosovitskiy et al. 2021) first trained ViTs on datasets of different sizes, then fine-tuned and tested on ImageNet (top-1 accuracy, fine-tuned at 384 × 384):

| First trained on | ViT-B/16 (86M numbers) | ViT-L/16 (307M numbers) |
|---|---|---|
| ImageNet: 1.3 million photos | 77.9% | 76.5% |
| ImageNet-21k: 14 million photos | 84.0% | 85.2% |
| JFT-300M: 303 million photos | 84.2% | 87.1% |

On the small dataset the **bigger** model does **worse**: it has too much freedom and too few hints. On the big one, it wins. With extra fine-tuning tricks, a larger ViT-H/14 reached **88.55%**, level with the best CNNs of 2020 (88.5%) at about a fifth of the training compute. A year later, DeiT (Touvron et al. 2021) showed a recipe of heavy data augmentation and regularization that trains a ViT-B on ImageNet alone to **81.8%** in under three days on one 8-GPU machine.

## Why it works

- **Patches are words.** Once an image is a list of tokens, the whole Transformer toolbox applies unchanged.
- **Global from the first layer.** Any patch can reach any other in one attention step. The paper found that some heads in early layers look across most of the image, while others stay local like a CNN's small filters, and the typical attention distance grows with depth.
- **Position tags restore the layout** (Step 8), and the **class token** gives one place to collect the answer.
- **Learned, not built in.** A CNN hard-wires "nearby pixels matter" and "shift doesn't change the label". ViT has to learn those from examples, which costs data but leaves room to learn better rules when data is plentiful.

## Where it can go wrong

- **Bag of patches.** Drop or break the position tags and layout information disappears (Step 8).
- **Small data, big model.** Without pre-training on a huge dataset or strong augmentation, ViT overfits (Step 10).
- **Square-law cost.** Smaller patches or bigger images make attention grow with the square of the patch count (Step 9).
- **Changing the image size.** Tags are learned for one grid size. At 384 × 384 there are 24 × 24 = 576 patches, so the 14 × 14 grid of tags has to be stretched (interpolated) to fit.
- **The grid ignores the object.** Patch borders fall wherever they fall; a small object can be split across four patches or squeezed inside one.
- **Hand-picked numbers.** Every number in Steps 2–7 was chosen to make the arithmetic readable. Real ViTs learn tables of 768 numbers per token, 12 heads per layer and 12 layers, and nobody writes them down by hand.
