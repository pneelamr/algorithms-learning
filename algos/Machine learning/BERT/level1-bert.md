# BERT — Level 1: ELI5

> **Example problems:** Sentiment classification of reviews, Question answering (SQuAD), Named-entity recognition  ·  **Type:** Self-supervised — masked language modeling (pretraining + fine-tuning)  ·  **Guarantee:** No global-optimum guarantee; O(n²·d) per layer like any transformer encoder; fine-tuning adds only a small output layer
> **Used for:** Pretraining a bidirectional transformer encoder on masked-word prediction, then fine-tuning it for language-understanding tasks
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a fill-in-the-blank game: "The movie was ___, I loved it!" You read the words **before and after** the blank, and the "I loved it" at the end tells you the blank is "great", not "boring".

BERT is a computer that played that game on millions of pages until it really understood how words fit together. After that, it only needs a few examples to learn a new job, like telling whether someone's movie review is **happy or grumpy**.
