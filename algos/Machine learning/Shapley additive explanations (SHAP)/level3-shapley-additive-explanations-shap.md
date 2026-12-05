# Shapley additive explanations (SHAP) — Level 3: High-school student

> **Example problems:** Explaining a credit-approval decision, Debugging a medical risk model, Global feature importance for any model  ·  **Type:** Model explanation — feature attribution (post hoc)  ·  **Guarantee:** The unique additive attribution satisfying local accuracy, missingness and consistency (Shapley axioms); exact cost exponential in the number of features, polynomial for trees (TreeSHAP)
> **Used for:** Explaining an individual prediction by splitting it fairly among the input features
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

A bank scores loan applications with a model that uses 3 features:

- **income**, in thousands of dollars per year;
- **debt**, existing debt payments as a % of income;
- **years** of credit history.

Real credit models are large tangles of trees or neural networks. To let you check every number, ours is a short formula. SHAP never looks inside it, though; SHAP only **runs** the model on different inputs, so the steps below work on any model.

**score = 20 + 0.6 × income − 0.5 × debt + 2 × years + bonus**

where **bonus = 15** if income ≥ 60 **and** debt ≤ 30 (a "strong and low-risk" combination), and 0 otherwise. **Approve if score ≥ 60.**

| | income | debt | years |
|---|---|---|---|
| **Applicant** | 75 | 20 | 2 |
| **Reference** (a typical applicant) | 50 | 35 | 8 |

**Question:** the applicant is approved. How much did each feature contribute?

## Step 1 — Score the applicant and the reference

- Applicant: 20 + 0.6 × 75 − 0.5 × 20 + 2 × 2 + 15 = 20 + 45 − 10 + 4 + 15 = **74** (approved)
- Reference: 20 + 0.6 × 50 − 0.5 × 35 + 2 × 8 + 0 = 20 + 30 − 17.5 + 16 + 0 = **48.5** (declined; debt 35 > 30 means no bonus)

**Gap to explain: 74 − 48.5 = 25.5 points.** SHAP will split exactly these 25.5 points among income, debt and years.

## Step 2 — Score every "team" of features

A **team** is a set of features that use the applicant's real values; every feature outside the team keeps the reference value. Three features give 2 × 2 × 2 = **8 teams**:

| Team using the applicant's values | income | debt | years | Bonus? | Score |
|---|---|---|---|---|---|
| none (the reference) | 50 | 35 | 8 | no | **48.5** |
| income | 75 | 35 | 8 | no (debt 35) | **63.5** |
| debt | 50 | 20 | 8 | no (income 50) | **56** |
| years | 50 | 35 | 2 | no | **36.5** |
| income + debt | 75 | 20 | 8 | **yes** | **86** |
| income + years | 75 | 35 | 2 | no | **51.5** |
| debt + years | 50 | 20 | 2 | no | **44** |
| all three (the applicant) | 75 | 20 | 2 | yes | **74** |

For example, "income + debt" = 20 + 45 − 10 + 16 + 15 = 86: income and debt are the applicant's, years is the reference 8, and both bonus conditions hold.

## Step 3 — Let the features arrive in every order

Start at the reference (48.5) and swap in the applicant's values one feature at a time. A feature's **credit** in an order is how much the score changes at the moment it arrives. There are 3 × 2 × 1 = **6 orders**:

| Arrival order | income's credit | debt's credit | years' credit |
|---|---|---|---|
| income, debt, years | 63.5 − 48.5 = 15 | 86 − 63.5 = 22.5 | 74 − 86 = −12 |
| income, years, debt | 15 | 74 − 51.5 = 22.5 | 51.5 − 63.5 = −12 |
| debt, income, years | 86 − 56 = 30 | 56 − 48.5 = 7.5 | −12 |
| debt, years, income | 74 − 44 = 30 | 7.5 | 44 − 56 = −12 |
| years, income, debt | 51.5 − 36.5 = 15 | 22.5 | 36.5 − 48.5 = −12 |
| years, debt, income | 30 | 44 − 36.5 = 7.5 | −12 |

Each row adds up to 25.5: whichever order you use, the credits always total the gap. But the split depends on the order. Income gets 15 if it arrives before debt and 30 if after, because **whoever arrives second completes the bonus combination** and collects its 15 points.

## Step 4 — Average over the orders

- **income:** (15 + 15 + 30 + 30 + 15 + 30) / 6 = 135 / 6 = **+22.5**
- **debt:** (22.5 + 22.5 + 7.5 + 7.5 + 22.5 + 7.5) / 6 = 90 / 6 = **+15**
- **years:** (−12 × 6) / 6 = **−12**

**Check:** 22.5 + 15 − 12 = **25.5** ✓. These three numbers are the applicant's **SHAP values**.

Where they come from:

- **income** = 0.6 × (75 − 50) = 15 from its own term, plus **half the bonus** (7.5).
- **debt** = −0.5 × (20 − 35) = 7.5 from its own term, plus **the other half of the bonus** (7.5).
- **years** = 2 × (2 − 8) = −12: a short history costs 12 points, and years plays no part in the bonus.

Averaging over orders split the teamwork bonus **evenly** between the two features that created it.

## Step 5 — The waterfall

```
reference score                                    48.5
+ income 75 (vs 50)        ███████████  +22.5  →   71.0
+ debt 20% (vs 35%)        ███████      +15.0  →   86.0
+ years 2 (vs 8)          ██████        −12.0  →   74.0   = the applicant's score
```

Read it as: "Starting from a typical applicant, high income and low debt pushed the score up by 37.5 points; a short credit history pulled it down by 12."

## Step 6 — Why not something simpler?

**Idea A, "each feature alone":** change one feature from the reference and see what happens (the second, third and fourth rows of Step 2).

- income +15, debt +7.5, years −12, total **10.5**. That misses the 15-point bonus completely, because the bonus only appears when income *and* debt change together.

**Idea B, "remove one feature":** start from the applicant and put back one reference value.

- income 74 − 44 = +30, debt 74 − 51.5 = +22.5, years 74 − 86 = −12, total **40.5**. That counts the bonus **twice**, once for income and once for debt.

**SHAP (Shapley):** income +22.5, debt +15, years −12, total **25.5**: the bonus counted exactly once and shared fairly.

**And a feature the model ignores?** Add a fourth feature the formula never uses, say the applicant's postal code. Swapping it in never changes the score, so every one of its credits is 0 and its SHAP value is exactly **0**.

## Step 7 — "Compared with whom?" matters

Repeat Steps 1–4 with a different reference: a **typical approved applicant** with income 70, debt 25 and 10 years, who scores 84.5.

| | income | debt | years | Total |
|---|---|---|---|---|
| SHAP vs typical applicant (48.5) | +22.5 | +15 | −12 | +25.5 |
| SHAP vs typical *approved* applicant (84.5) | +3 | +2.5 | **−16** | −10.5 |

Same applicant, same model, different question. Against everyone, income and debt look great. Against approved applicants, both are only slightly better than usual, and the short history (2 years vs 10) is the main thing holding the score down.

**What SHAP software actually does** is use a *background sample* of many past applicants as the reference and average the answers. With a background of four applicants, (50, 35, 8), (70, 25, 10), (40, 45, 3) and (90, 15, 20), whose average score is 70.5, the SHAP values are income **+11.25**, debt **+8.75** and years **−16.5**. They add up to 74 − 70.5 = **3.5**, and each one is just the average of the four separate answers.

## Why it works

- **Every order gets a vote.** Teamwork effects like the bonus show up as "whoever arrives second gets it". Averaging over all orders gives each teammate an equal share.
- **The credits always add up.** In every single order the credits total the gap, so their averages do too. This is called *local accuracy*.
- **Fairness rules force this answer.** Shapley proved that averaging over orders is the *only* way to split a total that (1) adds up exactly, (2) treats interchangeable features equally, (3) gives 0 to a feature that never changes anything, and (4) works piece by piece when a score is a sum of parts (Level 5).

## Where it can go wrong

- **The reference is a choice.** Step 7 showed that the explanation answers "compared with whom?". Report the reference along with the numbers.
- **Made-up applicants.** Team rows mix real and reference values, for example income 75 with debt 35. If such combinations never occur in reality, the model's score on them may be meaningless, and the explanation inherits that.
- **Linked features.** If income and debt usually move together, swapping one without the other creates exactly those unrealistic mixes. Different SHAP variants handle this differently and give different numbers (Level 5).
- **Model, not world.** "Years: −12" says what *this model* does with years of history, not that a longer history causes repayment.
- **Scale.** Here there were 8 teams. With 30 features there are 2³⁰ ≈ 1.07 billion, so real tools estimate from samples or use model-specific shortcuts.
- **Probability vs score.** If a model outputs a probability through a squashing curve, the pushes add up exactly in log-odds but not in percentage points. Libraries let you choose which scale to explain.
