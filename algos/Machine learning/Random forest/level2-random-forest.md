# Random forest — Level 2: ELI10

> **Example problems:** Credit risk / loan default, Feature-importance ranking, Medical diagnosis  ·  **Type:** Supervised — bagging (parallel ensemble of decision trees)  ·  **Guarantee:** No optimality guarantee; generalization error converges as trees → ∞, bounded by tree strength and correlation (Breiman 2001)
> **Used for:** Robust, low-tuning classification and regression by averaging many decorrelated decision trees
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A bank has records of past borrowers: their income, how many payments they missed, how much of their income already goes to debts, and whether they paid back their loan. A new person applies. **Will they repay?**

One way to decide is a **decision tree**: a flowchart of yes/no questions such as "Missed 2 or more payments?" → "Debt above 40% of income?" → answer. Trees are easy to read, but they have a weakness: they are **jumpy**. Change a few past borrowers and the tree can pick a completely different first question, which changes many of its answers. A tree also tends to memorize odd one-off cases.

A random forest keeps what is good about trees and fixes the jumpiness: **grow hundreds of different trees and let them vote.**

## The analogy, expanded

Back to the sweet jar. Asking a crowd only helps if the people in it **make different mistakes**. If everyone copied the same loud classmate, a hundred guesses would be no better than one.

So a random forest deliberately makes its trees different, in two ways:

- **Different practice sets.** Each tree learns from its own random pick of past borrowers, drawn *with replacement* (like pulling names from a hat and putting each name back). Some borrowers get picked twice or three times, and about a third don't get picked at all.
- **Different clues at each question.** Whenever a tree chooses its next question, it may only consider a random handful of the measurements. One tree might have to decide without looking at debt, so it finds the next-best question instead.

Each tree on its own is a bit worse than one carefully built tree. But their mistakes don't line up, so **the vote is better than any single tree**.

## The plain walk-through

1. **Decide how many trees** to grow, say 500.
2. **For each tree, make a practice set:** pick as many borrowers as there are in the records, at random, putting each back after picking.
3. **Grow the tree on that practice set.** At every question, pick a few measurements at random (say 2 of the 3) and choose the best yes/no question using only those. Keep asking questions until each group is all "repaid" or all "defaulted".
4. **Repeat** until you have all 500 trees. They don't depend on each other, so a computer can grow them all at the same time.
5. **To judge a new applicant,** send them down every tree. Each tree votes "repay" or "default".
6. **The majority wins.** The share of votes is a useful extra: "430 of 500 trees say default" is much more certain than "260 of 500".
7. **Free report card:** each borrower was left out of about a third of the trees. Ask only *those* trees about that borrower and see if they get it right. That gives an honest accuracy score without setting aside any data for testing (this is called the **out-of-bag** score).

## Why it matters

- **Accurate with little fuss.** Random forests are one of the strongest "just works" methods for tables of data. The default settings are often close to the best ones.
- **Adding trees doesn't cause overfitting.** With more trees the vote just settles down toward a fixed answer. (The trees themselves can still overfit noisy data; more trees don't fix that.)
- **Says which measurements matter.** By tracking how much each measurement helped the trees, or how much worse they do when that measurement is scrambled, a forest ranks the measurements by importance. Doctors and banks use this to see what drives a prediction.
- **Handles messy data.** Numbers on very different scales (income in dollars, missed payments as a count) need no rescaling, and unhelpful measurements mostly get ignored.
- **Used everywhere:** loan default, medical diagnosis from test results, predicting which customers will leave, identifying land types from satellite images.

## The honest caveats

- **Less readable.** One tree is a flowchart you can check by hand. Five hundred trees are not, which matters when a bank must explain why it turned someone down.
- **Tiny data, little gain.** With a dozen borrowers, one tree is about as good as a forest (Level 3 shows this). The crowd helps most when data are noisy and plentiful.
- **Bigger and slower to use** than one tree: every prediction asks every tree.
- **Can't predict beyond what it has seen.** For number predictions (like a price), a forest averages past values, so it never predicts higher than the highest price in its records.
- **Importance scores can mislead.** The simple "how much did it help" score favours measurements with many different values, and when two measurements carry the same information they split the credit between them.
