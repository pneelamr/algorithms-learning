# Decision trees (CART) — Level 1: ELI5

> **Example problems:** Loan approval / credit risk, Titanic survival prediction, House-price regression  ·  **Type:** Supervised — classification & regression (rule-based)  ·  **Guarantee:** Greedy top-down splits, no global optimality (optimal tree learning is NP-complete, Hyafil–Rivest 1976); O(d·n log n) per level with presorting
> **Used for:** Learning interpretable if-then rules; the base learner for random forests and boosting
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Think of the game "Twenty Questions": you find out what someone is thinking of by asking yes-or-no questions, one at a time, and each answer tells you which question to ask next. Good players ask the question that splits the possibilities best first.

A decision tree is a computer playing that game with examples. It looks at lots of past cases and **picks the question that best sorts them into tidy groups**, then asks another question inside each group, until every group is nearly all one answer.

A bank can use it to decide on loans: "Has this person missed payments before? If not, do they earn enough?", and the answers lead to "probably pays back" or "probably doesn't".
