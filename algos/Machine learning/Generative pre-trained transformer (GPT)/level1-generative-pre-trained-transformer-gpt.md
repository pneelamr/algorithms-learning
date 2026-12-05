# Generative pre-trained transformer (GPT) — Level 1: ELI5

> **Example problems:** Text generation (next-word prediction), Code completion, Few-shot classification by prompting  ·  **Type:** Self-supervised — autoregressive language modeling (pretraining)  ·  **Guarantee:** No global-optimum guarantee; next-token loss falls as a power law in parameters, data and compute (empirical scaling laws, Kaplan et al. 2020); generating n tokens takes n sequential forward passes
> **Used for:** Pretraining a decoder-only transformer on next-token prediction, then fine-tuning or prompting it for downstream tasks
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a friend who has read a whole library of storybooks and plays a game called **"what word comes next?"** You say "Once upon a…" and your friend says "time!" You say "The cat sat on the…" and your friend says "mat!"

GPT is a computer that got very, very good at that one game by practising on more books than any person could ever read. To tell a story, it guesses one word, adds it to the end, and guesses again, over and over, so a whole story grows **one word at a time**.
