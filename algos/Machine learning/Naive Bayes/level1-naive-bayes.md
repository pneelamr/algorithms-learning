# Naive Bayes — Level 1: ELI5

> **Example problems:** Spam filtering, Document / sentiment classification, Medical diagnosis from symptoms  ·  **Type:** Supervised — probabilistic classification (generative)  ·  **Guarantee:** Closed-form fit in one pass, O(nd); Bayes-optimal only if features are conditionally independent given the class
> **Used for:** Fast probabilistic classification with many features, especially text
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a detective guessing whether a letter is from a sneaky prankster or from Grandma. The detective checks one clue at a time: "prankster letters often say *free*", "Grandma's letters often say *cookies*". Every clue makes one guess a bit stronger, and at the end the detective picks whichever guess got stronger.

Naive Bayes is that detective. It's called *naive* because it pretends every clue is separate and doesn't notice that some clues usually come together, but it's quick, it learns just by counting, and it's surprisingly good at spotting junk mail.
