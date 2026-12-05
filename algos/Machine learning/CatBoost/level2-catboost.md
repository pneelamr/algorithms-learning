# CatBoost — Level 2: ELI10

> **Example problems:** Customer churn prediction with categorical features, Search ranking, Demand forecasting  ·  **Type:** Supervised — gradient-boosted decision trees (ordered boosting, categorical features)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; ordered boosting and ordered target statistics remove the prediction shift of plain target encoding (Prokhorenkova et al. 2018); symmetric (oblivious) trees predict in O(depth)
> **Used for:** Gradient boosting that handles categorical features natively without target leakage
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A phone company wants to know **which customers are about to cancel** ("churn"), so it can offer them a deal first. For every past customer it has a row in a table:

- **numbers**, like how many months they've been a customer;
- **words**, like the contract type (*monthly* or *yearly*), the payment method, or the city;
- and the answer: did they leave or not?

Decision trees, the building blocks CatBoost uses, ask number questions like "tenure under 17 months?". They can't directly ask about words. **CatBoost** (from Yandex, released in 2017; the name is short for "**cat**egorical **boost**ing") is a tree method built to handle the word columns well, without cheating.

## The analogy, expanded

**How do you turn a word into a number?** A natural idea: replace "monthly" with **the fraction of monthly customers who left**. If 3 of 5 monthly customers left, "monthly" becomes about 0.6. That's a great clue, and it's called a **target statistic**.

**The cheat.** Suppose one column is a coupon code that every customer has a different one of. For a customer who left, "the fraction of people with this code who left" is computed from one person: themselves. So it says "100% left". For a customer who stayed it says "0% left". The column now looks like a **perfect predictor**, and the computer will happily build its whole model on it. Then a new customer arrives with a code nobody has seen, and the clue is worthless. The model learned the answers, not a pattern.

**CatBoost's fix: a line.** Shuffle the customers into a random line. For each customer, compute the clue using **only the customers ahead of them in line**. Your own answer never touches your own clue, so a useless column (like a one-of-a-kind coupon code) looks useless, as it should. The first few people in line have little history to go on, so CatBoost repeats this with several different shuffles.

**The same trick, a second time.** CatBoost is a **boosting** method: it builds hundreds of small trees one after another, and each new tree tries to fix the mistakes left by the trees before it. But "how big was the mistake on customer #7?" has the same cheating problem: the earlier trees already looked at customer #7's answer, so the mistake looks smaller than it really is. CatBoost's **ordered boosting** measures each customer's mistake with a model built only from customers ahead of them in line.

**Symmetric trees.** Each CatBoost tree asks **the same question across a whole level**: every branch at level 1 asks "tenure under 17?", every branch at level 2 asks "monthly contract?". A tree with 6 levels is just 6 yes/no answers that spell out a box number from 0 to 63. That makes predictions very fast and keeps each tree simple, so it is less likely to memorize noise.

## The plain walk-through

1. **Mark the word columns** (contract, payment method, city) as categorical.
2. **Shuffle** the customers into a random line (several lines, really).
3. **Turn words into numbers** with the "only people ahead of you" rule. CatBoost also tries **combinations**, such as "monthly *and* paid by check", which can be much stronger clues than either word alone.
4. **Start with a simple guess**, such as "everyone has the average chance of leaving".
5. **Build a small symmetric tree** that best explains the current mistakes, measured honestly (ordered boosting).
6. **Add a small step** of that tree's correction to everyone's score.
7. **Repeat** steps 5–6 hundreds of times, stopping when a held-out check stops improving.
8. **For a new customer**, turn their words into numbers using all past customers, run them through every tree, and add up the corrections to get a chance of leaving.

## Why it matters

- **Real tables are full of words.** Product IDs, cities, device types, store numbers: CatBoost uses them directly, without hand-made encodings.
- **Less leakage, less overfitting.** The "only people ahead of you" rule stops the model from fooling itself, which matters most on small or medium datasets.
- **Good results with default settings.** CatBoost is known for working well before any tuning, which saves time.
- **Fast predictions.** Symmetric trees turn prediction into a handful of comparisons per tree, which is useful when a search engine must score thousands of results instantly.
- **Same family, different strengths.** It solves the same kinds of problems as XGBoost and LightGBM (the previous entry in this list). Which one wins depends on the dataset.

## The honest caveats

- **Training can be slower** than LightGBM on large, mostly-numeric data, and the most careful "ordered" mode uses more memory.
- **Randomness.** Different shuffles give slightly different models. Fix the random seed for repeatable results.
- **Still trees.** It can't predict values outside the range it saw (a price twice as high as any in training), and it doesn't understand text or images by itself.
- **You must say which columns are categories.** A zip code stored as a number will be treated as a quantity (as if zip 90210 were "more" than 10001) unless you mark it.
- **Time order matters.** If the rows have a real time order (last month's customers before this month's), use it as the line instead of a random shuffle. Otherwise the clues can quietly use the future.
