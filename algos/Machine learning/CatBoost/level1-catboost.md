# CatBoost — Level 1: ELI5

> **Example problems:** Customer churn prediction with categorical features, Search ranking, Demand forecasting  ·  **Type:** Supervised — gradient-boosted decision trees (ordered boosting, categorical features)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; ordered boosting and ordered target statistics remove the prediction shift of plain target encoding (Prokhorenkova et al. 2018); symmetric (oblivious) trees predict in O(depth)
> **Used for:** Gradient boosting that handles categorical features natively without target leakage
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine guessing whether a new kid at school will like soccer, and the only clue is which street they live on. You could ask, "how many kids from that street like soccer?" But if you count the kid you're guessing about, you're peeking at the answer.

CatBoost fixes that by **lining everyone up and, for each kid, only listening to the kids ahead of them in line**, so nobody's own answer sneaks into their clue. Then a team of helpers takes turns guessing, and each new helper works on the mistakes the earlier helpers made. That's how it guesses which phone customers are about to leave.
