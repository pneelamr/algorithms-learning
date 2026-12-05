# Transformer (self-attention) — Level 1: ELI5

> **Example problems:** Machine translation (English → German), Text summarization, Speech recognition  ·  **Type:** Supervised / self-supervised — sequence modeling (neural network architecture)  ·  **Guarantee:** No global-optimum guarantee (non-convex training); self-attention costs O(n²·d) time and O(n²) memory per layer for sequence length n
> **Used for:** Modeling sequences by letting every token directly weigh every other token; the backbone of modern language, vision and speech models
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine every word in a sentence is a kid in a circle. To figure out what it means, each kid looks around at **all** the other kids at once and listens hardest to the ones that matter to it: the word "sat" listens to "cat", because the cat is the one sitting.

A Transformer is a machine built out of that **looking-and-listening**, done again and again. To turn an English sentence into German, it writes the German one word at a time, and before each word it looks back at the English words and listens most to the right one, like "cat" when it's about to say "Katze".
