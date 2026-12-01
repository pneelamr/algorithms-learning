# Hidden Markov models (Baum–Welch) — Level 1: ELI5

> **Example problems:** Part-of-speech tagging, Speech recognition, Gene finding in DNA sequences  ·  **Type:** Probabilistic sequence model — unsupervised training (EM)  ·  **Guarantee:** Forward–backward and Viterbi are exact dynamic programs, O(N²T); Baum–Welch never decreases likelihood but reaches a local optimum only
> **Used for:** Modeling sequences driven by hidden states: scoring (forward), decoding (Viterbi), and learning parameters (Baum–Welch)
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine your friend is behind a closed door playing with toys, and all you can hear are the sounds: a squeak, a rattle, a bang. You can't see the toys, but you know which toy usually makes which sound and which toy your friend likes to grab next, so you can make a very good guess about what they're playing with.

A hidden Markov model is that kind of **guessing what's hidden from the clues you can hear**. If you listen to lots of games, you can even work out the toys' sounds and your friend's habits all by yourself, by guessing, checking your guess, and guessing better.

Computers do this with sentences: they "hear" the words and guess each word's hidden job, like whether it names a thing or tells you what someone does.
