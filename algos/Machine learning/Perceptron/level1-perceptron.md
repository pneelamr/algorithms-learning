# Perceptron — Level 1: ELI5

> **Example problems:** Learning AND / OR logic gates, Spam vs. not-spam, Linearly separable two-class data  ·  **Type:** Supervised — linear binary classification (online)  ·  **Guarantee:** Converges in ≤ (R/γ)² mistakes if the data are linearly separable with margin γ (Novikoff 1962); never converges otherwise
> **Used for:** Learning a linear decision boundary online by correcting mistakes; the building block of neural networks
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a little robot at a door with two buttons. Its job is to open the door only when **both** buttons are pressed. At first it guesses badly. Every time it gets one wrong, you say "no!", and it turns its knobs a tiny bit toward the right answer. It never studies; it just fixes itself a little after each mistake.

That's a perceptron: **a guesser that adds up its clues, says yes or no, and nudges its knobs whenever it's wrong.** If there's a simple rule that splits the yeses from the noes, it's sure to find one and stop making mistakes. If no such simple rule exists, it keeps nudging forever.
