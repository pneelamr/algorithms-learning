# Shapley additive explanations (SHAP) — Level 2: ELI10

> **Example problems:** Explaining a credit-approval decision, Debugging a medical risk model, Global feature importance for any model  ·  **Type:** Model explanation — feature attribution (post hoc)  ·  **Guarantee:** The unique additive attribution satisfying local accuracy, missingness and consistency (Shapley axioms); exact cost exponential in the number of features, polynomial for trees (TreeSHAP)
> **Used for:** Explaining an individual prediction by splitting it fairly among the input features
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A bank uses a computer model to decide loan applications. It looks at things like **income**, **existing debt** and **how many years of credit history** the person has, and it outputs a score. Above the cut-off: approved. Below: declined.

An applicant is approved, or declined, and asks: **"Why?"** Often the law requires an answer: in the US, for example, lenders must tell a declined applicant the main reasons. But modern models can be huge tangles of hundreds of decision trees or millions of numbers inside a neural network. Nobody can read the reason off them directly.

**SHAP answers the question "how much did each piece of information push this particular decision up or down?"** For example:

- The typical applicant scores 48.5.
- This applicant scores 74.
- Income added +22.5, low debt added +15, and a short credit history took away −12.
- And 48.5 + 22.5 + 15 − 12 = 74 exactly.

The pushes always add up exactly to the gap between this person's score and the typical score. That's what "additive" means.

## The analogy, expanded

Three friends, Ana, Ben and Cal, enter a sandcastle contest and win 60 candies. How do you split them fairly?

**Idea 1, "what each did alone",** doesn't work. Ana alone builds a castle worth 10 candies, and Ben alone one worth 10. But together they build one worth 40, because Ana digs the moat while Ben stacks towers. The extra 20 came from **teamwork**, so who gets it?

**Idea 2, "what goes missing without them",** double-counts. Take Ana away and the castle loses her 10 plus the 20 of teamwork; take Ben away and it loses his 10 plus the same 20 again. The teamwork gets counted twice.

**Lloyd Shapley's idea** (1953; Shapley later shared the 2012 Nobel Prize in economics for related work on fair matching):

1. Imagine the friends **arriving one at a time**, in some order.
2. When each one arrives, credit them with **how much the castle improved** at that moment.
3. Do this for **every possible arrival order**, and give each friend their **average** credit.

Teamwork bonuses get shared out evenly between the teammates who made them possible, nobody is counted twice, and the credits always add up to the whole prize. Shapley proved this is the **only** way of splitting that satisfies a short list of fairness rules (Level 5).

SHAP (Lundberg & Lee, 2017) applies this to models: the "friends" are the **features** (income, debt, history), and the "prize" is **how far this applicant's score is from the typical score**.

## The plain walk-through

1. **Pick a reference.** Decide what "typical" means. Usually it's the average prediction over a sample of past applicants.
2. **Define "a feature hasn't arrived yet".** Replace that feature's value with values from typical applicants, so the model can't use the real one.
3. **Try arrival orders.** Start from the typical applicant. Swap in this applicant's real income and see how the score changes; then their debt; then their history. Each change is that feature's credit *in this order*.
4. **Average over orders.** With 3 features there are only 6 orders, so try them all. With 50 features there are more orders than atoms in the universe, so SHAP software samples orders, or uses shortcuts that work for particular kinds of models (decision trees are especially fast).
5. **Show the result.** A "waterfall" chart starts at the typical score, adds each feature's push in turn, and ends at this applicant's score.

**Zooming out.** Explain thousands of applicants and average the *size* of each feature's pushes, and you get a ranking of which features matter most to the model overall. That's the third example problem, global feature importance.

## Why it matters

- **Explaining decisions to people.** "Declined mainly because of high existing debt" is something a person can act on.
- **Debugging models.** Pneumonia-detecting image models have been caught keying on *which hospital an X-ray came from* rather than on the patient's lungs (Zech et al. 2018). Attribution tools like SHAP help catch a model leaning on something it shouldn't.
- **Catching unfairness.** If a feature that stands in for a protected attribute (a postal code standing in for ethnicity, say) gets big pushes, that's a warning sign.
- **Works with any model.** SHAP only needs to *run* the model on modified inputs, so it applies to trees, neural networks, anything. For tree models there's an exact, fast version (TreeSHAP), which is why it became popular with gradient-boosted trees.
- **The numbers add up.** Unlike many other importance scores, SHAP values always sum to the actual prediction minus the typical prediction.

## The honest caveats

- **"Compared to what?" changes the answer.** Compared with the average applicant, this person's income looks great. Compared with a typical *approved* applicant, their short credit history is the whole story. Different references give different explanations, and both are correct answers to different questions.
- **It explains the model, not the world.** A big SHAP value for "years of history" means *the model* uses it, not that history *causes* people to repay.
- **Linked features confuse it.** If income and job title always move together, SHAP has to decide how to split credit between them, and the different ways of doing so give different answers.
- **Fake applicants.** To "remove" a feature, SHAP plugs in values from other people, which can create combinations that never happen in real life (a student with a pension). The model's answers on those made-up inputs can be odd.
- **It can be slow.** Exact SHAP for a model with many features and no shortcut takes impossibly long, so most real numbers are estimates.
- **Explanations can be gamed.** Researchers have built models that behave unfairly on real inputs but innocently on SHAP's made-up inputs, so the explanation looks clean.
