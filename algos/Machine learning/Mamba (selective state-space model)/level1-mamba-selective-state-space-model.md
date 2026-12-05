# Mamba (selective state-space model) — Level 1: ELI5

> **Example problems:** Long-context language modeling, DNA sequence modeling, Audio waveform modeling  ·  **Type:** Self-supervised / supervised — sequence modeling (state-space architecture)  ·  **Guarantee:** No global-optimum guarantee; O(n) time in sequence length with a fixed-size state per step (parallel scan during training), versus attention's O(n²)
> **Used for:** Linear-time sequence modeling for long contexts, as an alternative to attention
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine listening to a very long story while holding one small notepad. Every time you hear a new word you decide: "That's important, write it down and rub out something old" or "That's just 'um', ignore it." Your notepad never gets bigger, so even a story that lasts all day is easy to keep up with.

Mamba reads like that. Some other computer readers flip back through **every page they've already read** for each new word, which gets slower and slower as the story grows. Mamba only looks at its little notepad, and it has learned which words are worth writing down.
