# AdaBoost — Level 3: High-school student

> **Example problems:** Face detection (Viola–Jones), Binary classification with decision stumps, Spam filtering  ·  **Type:** Supervised — boosting (sequential ensemble of weak learners)  ·  **Guarantee:** Training error ≤ exp(−2γ²T) if every weak learner beats chance by γ (Freund–Schapire 1997); sensitive to label noise
> **Used for:** Combining many weak learners into a strong classifier by reweighting misclassified examples
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Ten small image windows: 5 contain a face, 5 don't. Each window is described by two light/dark measurements, each on a 1–9 scale:

- **e = eye-band contrast**: how much darker the band across the eyes is than the cheeks below it;
- **n = nose-bridge contrast**: how much brighter the strip between the eyes is than the eyes beside it.

| Window | e | n | Label | Note |
|---|---|---|---|---|
| F1 | 2 | 9 | face (+1) | looking down, eyes washed out by light |
| F2 | 5 | 8 | face (+1) | |
| F3 | 7 | 2 | face (+1) | wearing glasses: the frame darkens the nose bridge |
| F4 | 8 | 2 | face (+1) | glasses |
| F5 | 9 | 2 | face (+1) | glasses |
| N1 | 2 | 2 | not face (−1) | wall |
| N2 | 3 | 3 | not face (−1) | sky |
| N3 | 4 | 1 | not face (−1) | shirt |
| N4 | 5 | 2 | not face (−1) | bookshelf |
| N5 | 6 | 3 | not face (−1) | window frame |

**Weak rules: decision stumps.** A stump looks at one measurement and one cut-off, e.g. "e > 6.5 → face, otherwise not". Cut-offs sit halfway between neighbouring values.

**The best single stump gets 8 of 10 right.** No stump separates these faces: the faces are either strong on e *or* strong on n.

## Step 1 — Round 1 with equal weights

Every window starts with weight **0.1** (the weights always add up to 1).

1. **Pick the stump with the smallest weighted error.** The winner is **h₁: "e > 6.5 → face"**. It's wrong on F1 and F2 (faces with weak eye contrast), so its weighted error is ε₁ = 0.1 + 0.1 = **0.2**. (Runners-up such as "e > 4.5" have error 0.3.)
2. **Voting strength:** α = ½ · ln((1 − ε) / ε). Here α₁ = ½ · ln(0.8 / 0.2) = ½ · ln 4 = **0.693**.
3. **Reweight.** Multiply each wrong window's weight by e^α = **2** and each right one's by e^(−α) = **0.5**:
   - F1, F2: 0.1 × 2 = 0.2 each
   - the other 8: 0.1 × 0.5 = 0.05 each
   - total = 0.4 + 0.4 = 0.8, so divide everything by 0.8 to make the weights add up to 1 again.

| | F1 | F2 | F3 | F4 | F5 | N1 | N2 | N3 | N4 | N5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Weight after round 1 | **0.25** | **0.25** | 0.0625 | 0.0625 | 0.0625 | 0.0625 | 0.0625 | 0.0625 | 0.0625 | 0.0625 |

The two missed faces now hold **half** of all the weight (0.25 + 0.25). That always happens: AdaBoost's reweighting gives the just-missed examples exactly ½.

## Step 2 — Round 2 focuses on F1 and F2

4. **Best stump now:** **h₂: "n > 5.5 → face"**. It gets F1 and F2 right (they have big n) and all non-faces right, but misses F3, F4, F5 (glasses). Error ε₂ = 3 × 0.0625 = **0.1875**.
5. α₂ = ½ · ln(0.8125 / 0.1875) = ½ · ln(13/3) = **0.733**.
6. **Reweight** (×e^0.733 = ×2.08 for wrong, ×0.48 for right, then renormalize):

| | F1 | F2 | F3 | F4 | F5 | N1–N5 (each) |
|---|---|---|---|---|---|---|
| Weight after round 2 | 0.154 | 0.154 | **0.167** | **0.167** | **0.167** | 0.038 |

**Surprise:** the two-rule team 0.693·h₁ + 0.733·h₂ is *worse* than h₁ alone. For F3, h₁ says +1 and h₂ says −1, giving 0.693 − 0.733 = −0.04, so F3, F4 and F5 are all wrong: **3 mistakes** instead of 2. AdaBoost's training error doesn't have to fall every round. Keep going.

## Step 3 — Round 3

7. **Best stump now:** **h₃: "n > 1.5 → face"**. It's right on every face and on N3, but wrong on N1, N2, N4, N5. That's 4 of 10 windows wrong! But those four non-faces carry little weight now: ε₃ = 4 × 0.038 = **0.154**, the smallest error yet.
8. α₃ = ½ · ln(0.846 / 0.154) = ½ · ln 5.5 = **0.852**, the loudest vote of all.

A rule that's wrong 40% of the time "by count" gets the biggest say, because it's right on the examples that currently matter most.

## Step 4 — The final vote

**F(x) = 0.693·h₁(x) + 0.733·h₂(x) + 0.852·h₃(x)**, and the window is a face if F(x) > 0. Each h gives +1 (face) or −1 (not face).

| Window | h₁ (e > 6.5) | h₂ (n > 5.5) | h₃ (n > 1.5) | F(x) | Verdict |
|---|---|---|---|---|---|
| F1, F2 | −1 | +1 | +1 | −0.693 + 0.733 + 0.852 = **0.892** | face ✓ |
| F3, F4, F5 | +1 | −1 | +1 | 0.693 − 0.733 + 0.852 = **0.812** | face ✓ |
| N1, N2, N4, N5 | −1 | −1 | +1 | **−0.574** | not face ✓ |
| N3 | −1 | −1 | −1 | **−2.279** | not face ✓ |

**All 10 correct**, from three rules that are each wrong on 2, 3 and 4 windows. Reading the vote as a plain rule: *"face if the nose bridge shows at least a little contrast, and either the eyes or the nose bridge is strong."* Stump h₃ acts as a tie-breaker that lets one strong feature win.

**New windows:**

| Window (e, n) | Votes | F(x) | Verdict |
|---|---|---|---|
| (8, 7) | +1, +1, +1 | 2.279 | face, very confident |
| (3, 7) | −1, +1, +1 | 0.892 | face |
| (6, 2) | −1, −1, +1 | −0.574 | not face |
| (7, 1) | +1, −1, −1 | −0.892 | not face: strong eyes but no nose bridge at all |

## Step 5 — How sure is the team?

- **A guaranteed ceiling on training mistakes.** Multiply the normalizers from each round: Z₁·Z₂·Z₃ = 0.8 × 0.781 × 0.722 = **0.451**. AdaBoost guarantees the fraction of training windows it gets wrong is at most this product. Each round with ε < ½ multiplies the ceiling by something less than 1, so it heads to 0. Once it drops below 1/10, zero mistakes is forced. (Here we reached zero early.)
- **Margins.** Divide |F(x)| by the total vote 0.693 + 0.733 + 0.852 = 2.278 to get each window's **margin** between 0 (a coin flip) and 1 (unanimous). The smallest margin is 0.574 / 2.278 = **0.25** (N1, N2, N4, N5). Running more rounds keeps the training error at 0 but tends to raise the smallest margin, to **0.33** after 200 rounds, though not every round. Bigger margins mean a more confident, more robust team. That's why AdaBoost often keeps improving on new data after it stops making training mistakes.

## Why it works

- **Each round attacks the current weak spot.** Reweighting makes the last rule's mistakes worth exactly half, so the next rule must do something different. h₂ fixed F1 and F2; h₃ fixed the glasses faces.
- **Votes are weighted by quality.** α = ½ · ln((1 − ε)/ε) is big when ε is small, 0 when ε = ½ (a coin flip gets no vote), and would be negative for a worse-than-chance rule (flip it and it's useful).
- **Simple rules add up to complex shapes.** Each stump is a single straight cut. Weighted sums of cuts make staircase-shaped boundaries that no single stump can draw.

## Where it can go wrong

- **One wrong label.** Relabel N3 = (4, 1) as a "face" by mistake and rerun. It sits among the non-faces, so most rules miss it, and every miss pushes its weight back up to about **0.2**, twice its starting 0.1. Later rounds keep coming back to it. By round 10 the team has bent itself to fit it: windows (4, 1) and (4, 2) now count as faces, a little "face island" in the middle of the non-faces. AdaBoost trusts labels completely.
- **No rule beats a coin flip.** If every stump has weighted error ≥ ½, α ≤ 0 and AdaBoost stalls. That happens with useless features or too weak a rule family.
- **Rules that can't combine features.** Stumps look at one feature at a time, so the vote is a sum of one-feature effects. A pattern like "face only if e and n are *both* high, or *both* low" can't be built from stumps. Use small trees (depth 2–3) as the weak rules instead.
- **Too many rounds on noisy data** keeps fitting the noise. Choose the number of rounds on held-out windows.
