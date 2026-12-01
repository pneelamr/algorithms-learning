# Gradient boosting — Level 2: ELI10

> **Example problems:** House-price regression, Click-through-rate prediction, Learning to rank (search)  ·  **Type:** Supervised — boosting (stagewise additive trees)  ·  **Guarantee:** Functional gradient descent on a differentiable loss; greedy stagewise fit, no global optimum; overfits without shrinkage or early stopping
> **Used for:** High accuracy on tabular data by adding trees that fit the current errors (negative gradients)
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

An estate agent wants to price houses automatically. For every house sold recently they know its size, its age, how far it is from the station, the neighbourhood, and the price it fetched. A new house comes on the market. **What is it worth?**

A single **decision tree** can answer ("bigger than 95 m²? → newer than 20 years? → about $290k"), but a tree that's small enough to be sensible is too crude, and a tree that's big enough to be precise memorizes quirks of past sales. Gradient boosting takes a different route: **build the answer out of many small trees, each one correcting the mistakes left by all the trees before it.**

## The analogy, expanded

Back to the line of friends guessing the pumpkin's weight. Three rules make the line work:

- **Start simple.** The first guess is the plainest possible: the average.
- **Each helper studies only the leftover mistakes.** If the guess so far is $30k too low on big houses, the next helper's whole job is to learn "big houses: add money". Helpers never redo work that's already done.
- **Take small steps.** Each helper's correction is only partly applied, say half or a tenth of it. That sounds slow, but it stops any one helper from over-correcting, and it leaves room for later helpers to refine the answer.

Each helper is a **tiny decision tree**, often just one or a few yes/no questions. Alone, each one is weak. Added together, hundreds of them make one of the most accurate prediction methods for tables of data.

## The plain walk-through

1. **Start with one number for everyone:** the average price of all past sales.
2. **Measure the leftovers.** For each past house, the leftover is *actual price − current guess*. Positive means "guess too low", negative means "guess too high".
3. **Grow a small tree that predicts the leftovers** from the houses' features. For example, it might learn that large houses have leftovers of about +$60k and small ones about −$36k.
4. **Add a fraction of that tree to the guess,** say half: large houses' guesses go up $30k, small ones' go down $18k.
5. **Repeat steps 2–4.** The next tree sees new leftovers. Maybe size is now mostly handled and *age* explains what's left, so that tree asks about age.
6. **Stop** when the guesses stop improving on houses held back for checking. Keep going too long and the trees start learning noise.
7. **To price a new house,** start from the average and add up every tree's small correction.

## Why it matters

- **Top accuracy on tables.** For spreadsheet-style data (customers, houses, transactions), gradient-boosted trees are behind a large share of winning entries in prediction competitions, and libraries such as XGBoost, LightGBM and CatBoost run them at large scale.
- **Flexible about the goal.** The same recipe can aim at different targets just by changing how a "mistake" is measured: prices (how far off), yes/no events like "will this ad be clicked?" (how surprised the model was), or **rankings**, such as ordering search results.
- **Finds combinations.** A tree with two or three levels can learn "big *and* new houses are worth extra", so boosting captures interactions without you listing them.
- **Handles messy columns.** Mixed units, skewed numbers and (in modern libraries) missing values need little preparation.

## The honest caveats

- **It can overfit.** Unlike a random forest, adding more boosting rounds eventually makes things *worse*: the later trees start chasing noise. You need held-out data to decide when to stop.
- **More knobs to tune.** Step size, number of trees and tree size interact. Small steps with many trees usually wins, but it costs time.
- **Sequential.** Each tree depends on the previous ones, so the trees can't be grown all at once the way a forest's can (though each single tree is still built in parallel).
- **Outliers pull hard.** With the usual "how far off, squared" measure of mistakes, one wildly wrong price (a typo) dominates the leftovers. Other mistake measures, such as how far off without squaring, are more robust.
- **Can't predict beyond what it has seen.** Like all tree methods, it won't predict a price higher than the patterns in its data support, so it extends trends poorly.
- **Hard to read.** Hundreds of trees added together are not a flowchart. Explanation tools are needed to say why a given house got its price.
