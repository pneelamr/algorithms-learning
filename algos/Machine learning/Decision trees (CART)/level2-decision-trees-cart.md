# Decision trees (CART) — Level 2: ELI10

> **Example problems:** Loan approval / credit risk, Titanic survival prediction, House-price regression  ·  **Type:** Supervised — classification & regression (rule-based)  ·  **Guarantee:** Greedy top-down splits, no global optimality (optimal tree learning is NP-complete, Hyafil–Rivest 1976); O(d·n log n) per level with presorting
> **Used for:** Learning interpretable if-then rules; the base learner for random forests and boosting
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A bank has records of past borrowers: how much each one earned, how many payments they had missed before, and whether they **repaid** the loan or **defaulted** (didn't pay it back). A new person applies. Should the bank say yes?

The bank wants a rule that:

- gets most past cases right,
- works on new people, and
- can be **explained**, because "the computer said no" isn't an acceptable answer for a loan.

A **decision tree** learns a flowchart of yes/no questions from the past cases. **CART** (*Classification And Regression Trees*, Breiman, Friedman, Olshen & Stone, 1984) is the classic recipe for building one.

## The analogy, expanded

Back to Twenty Questions. A bad first question ("Is it a left-handed giraffe?") splits the possibilities into a tiny group and a huge one, so you learn almost nothing. A good first question ("Is it alive?") splits them into two groups that are each simpler than before.

CART plays the game with the bank's records:

- A **question** looks like "Missed payments ≥ 2?" or "Income below $30,000?"
- A question is **good** if the two groups it creates are each **purer**, closer to all-repaid or all-defaulted, than the group you started with.
- It asks the best question, then plays a **separate game inside each group**, and keeps going.

The result is a tree: questions at the branch points, and an answer ("repaid" or "default") at each end, called a **leaf**.

## The plain walk-through

1. **Start with everyone** in one group.
2. **List every possible question.** For each number column, try every cut point between neighbouring values ("income below 24? below 27.5? below 31.5? …").
3. **Score each question** by how mixed-up the two resulting groups are. CART's usual measure is the **Gini impurity**: 0 for a perfectly pure group, 0.5 for a 50/50 mix of two outcomes. Weight each group's score by its size and add them.
4. **Pick the question with the lowest combined score** and split the group in two.
5. **Repeat inside each new group**, as if it were the whole problem.
6. **Stop** when a group is pure, too small, or the tree is deep enough.
7. **Prune.** Cut back branches that only explain one or two odd cases, keeping the ones that still help on records the tree wasn't built from.
8. **Use it.** For a new applicant, start at the top, answer each question, follow the branch, and read the answer at the leaf.

CART can also predict a **number** (a house price, say) instead of a yes/no. Then each leaf holds an average, and "messiness" means how spread out the numbers in a group are.

## Why it matters

- **Readable.** The whole model is a flowchart you can print. A loan officer can see *why* someone was declined: "missed 2 or more payments".
- **Little preparation.** No need to rescale columns: a cut point only cares about order, so income in dollars or thousands gives the same tree. Yes/no columns, categories and numbers all work.
- **Finds combinations.** "Low income matters *only if* there were no missed payments" falls out naturally from asking questions inside groups.
- **Fast.** Predicting takes a handful of comparisons.
- **The building block of champions.** Random forests average hundreds of trees, and gradient boosting adds trees one after another to fix the previous ones' mistakes. Both are among the most accurate methods for table-shaped data, and both are later in this list.

## The honest caveats

- **It memorizes if you let it.** A tree can keep asking questions until every past borrower has a leaf of their own, which is perfect on old data and poor on new people. Pruning or stopping early is essential.
- **Greedy, not perfect.** CART picks the best question *right now*, without looking ahead. A question that looks useless alone but is brilliant combined with a second one can be missed.
- **Jumpy.** Change a few records and the top question can change, giving a completely different-looking tree. That's one reason forests average many trees.
- **Blocky.** Every question cuts along one column, so a smooth rule like "debt divided by income" is approximated by a staircase of cuts.
- **Readable isn't the same as fair.** A tree can still learn unfair patterns hidden in the data; seeing the rule just makes them easier to spot.
