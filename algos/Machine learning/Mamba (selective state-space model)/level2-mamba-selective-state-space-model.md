# Mamba (selective state-space model) — Level 2: ELI10

> **Example problems:** Long-context language modeling, DNA sequence modeling, Audio waveform modeling  ·  **Type:** Self-supervised / supervised — sequence modeling (state-space architecture)  ·  **Guarantee:** No global-optimum guarantee; O(n) time in sequence length with a fixed-size state per step (parallel scan during training), versus attention's O(n²)
> **Used for:** Linear-time sequence modeling for long contexts, as an alternative to attention
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A language model writes one word at a time, and each new word depends on what came before: a name mentioned 50 pages ago, a rule stated at the top of a program. So the model needs some way to **remember the past**.

The Transformer (the "T" in GPT) remembers by keeping **everything**. For each new word it looks back at every earlier word and asks how relevant each one is. That's powerful, but the cost grows quickly: twice as much text means about four times as much comparing during training, and the stored notes grow with every word. For a whole book, a long genome or an hour of audio, that becomes slow and memory-hungry.

Mamba (Gu & Dao, 2023) asks: **can a model keep a small, fixed-size memory and still remember the right things?**

## The analogy, expanded

Think of three ways to listen to a long story:

- **The Transformer way: a recording.** Keep a recording of everything, and for every new word, rewind and scan the whole thing. Nothing is lost, but each step takes longer than the last.
- **The old fixed-rule way: a leaky notepad.** Keep a small notepad, but use the same rule for every word, such as "write each word down lightly; old notes fade at the same speed". It's fast, but "um" gets written as firmly as the secret password, so important notes get smudged by unimportant ones. Earlier **state-space models** such as S4 (2021) worked like this.
- **The Mamba way: a choosy notepad.** Same small notepad, but for each word you decide **how much** to write and **how much** to let old notes fade. A password: press hard and clear space for it. An "um": barely touch the page, so old notes stay sharp.

Being choosy, which the paper calls **selection**, is the whole idea. The notepad's size never changes, so each new word costs the same, however long the story is.

## The plain walk-through

For every word, inside each Mamba layer:

1. **Turn the word into numbers** (a list of a few hundred to a few thousand numbers, as in every language model).
2. **Peek at the last few words** with a tiny sliding window, so the layer sees short phrases, not only single words.
3. **Decide how choosy to be.** From the current word, compute a "focus" setting called **Δ** (delta). Big Δ means "this matters: write it in and let old notes fade". Small Δ means "ignore this, keep the notes as they are".
4. **Update the notepad:** new notes = (old notes, faded by an amount set by Δ) + (this word's information, scaled by Δ).
5. **Read from the notepad** to produce this layer's output for this word. The word also decides what to read out.
6. **Pass it on** to the next layer. A Mamba model stacks a few dozen such layers.

**Training trick.** Reading word by word is fast when generating text, but slow for training, which wants to process a whole document at once. Mamba's authors noticed that the "fade, then add" updates can be combined in any grouping, the way you can add up a long list of numbers in pairs, then pairs of pairs. So a graphics card can work on all the words in parallel (a **parallel scan**). They also wrote the code to keep the notepads in the chip's small, fast memory rather than shuffling them through the big, slow memory.

## Why it matters

- **Speed when writing text.** Each new word costs the same, so Mamba generated text with about **5 times the throughput** of a similar-sized Transformer in the paper's tests.
- **Quality.** A 3-billion-parameter Mamba matched Transformers **twice its size** on standard language benchmarks in the paper.
- **Really long inputs.** On DNA, its predictions kept getting better as the context grew to about **a million** letters. On a made-up recall task it was trained on sequences of 256 tokens and still worked on sequences **4,000 times longer**.
- **Memory that doesn't grow.** A Transformer generating word 100,000 stores notes for all 99,999 earlier words. Mamba stores the same small notepad at word 100,000 as at word 10.

## The honest caveats

- **A small notepad can't hold everything.** Ask it to copy out a long passage word for word, or to look up one of thousands of facts from earlier in the text, and a fixed memory eventually runs out of room. Transformers, which keep everything, do better at that kind of exact recall.
- **It has to decide when it writes.** Mamba chooses what to keep at the moment it reads a word. If something only turns out to matter later, it may already be gone.
- **Mixing works well.** Many recent models are **hybrids**: mostly Mamba-style layers, plus a few attention layers for exact recall.
- **Newer and less tested.** Transformers have years of tooling, tricks and huge trained models behind them. Mamba needs special GPU code to be fast, and the largest, most capable language models today are still mostly attention-based.
