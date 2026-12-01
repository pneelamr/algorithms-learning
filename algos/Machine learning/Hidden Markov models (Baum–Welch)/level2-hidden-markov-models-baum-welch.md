# Hidden Markov models (Baum–Welch) — Level 2: ELI10

> **Example problems:** Part-of-speech tagging, Speech recognition, Gene finding in DNA sequences  ·  **Type:** Probabilistic sequence model — unsupervised training (EM)  ·  **Guarantee:** Forward–backward and Viterbi are exact dynamic programs, O(N²T); Baum–Welch never decreases likelihood but reaches a local optimum only
> **Used for:** Modeling sequences driven by hidden states: scoring (forward), decoding (Viterbi), and learning parameters (Baum–Welch)
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

Take the sentence **"fish can swim"**. Every one of those words can do two jobs:

- **fish** can be a thing ("a fish") or an action ("we fish").
- **can** can be a thing ("a tin can") or a helping action word ("I can").
- **swim** can be a thing ("a swim") or an action ("they swim").

A reader knows instantly that here it's *thing, action, action*. A computer only sees the words. **Part-of-speech tagging** is the job of labelling every word with its job (noun, verb, adjective, …), and it's one of the first steps in almost every language program. A hidden Markov model (HMM) is a classic way to do it.

## The analogy, expanded

Back to the friend behind the door. Two things are going on:

- **What's hidden:** which toy your friend holds at each moment. In a sentence, that's each word's job, its **tag**.
- **What you can observe:** the sound each toy makes. In a sentence, that's the word itself.

You know two kinds of habit:

1. **Which toy comes next.** After the drum, your friend usually grabs the trumpet. In English, after a noun a verb is likely; after "the", a noun is likely. These are the **transition** chances.
2. **What each toy sounds like.** The drum mostly bangs, but sometimes thuds. A noun tag often comes out as "fish" or "dog", rarely as "swim". These are the **emission** chances.

"Markov" means the model only remembers **one step back**: the next tag depends on the current tag, not on the whole history. That's a simplification, but it's what makes the math fast.

## The plain walk-through: three jobs

**Job 1 — How likely is this sentence? (the forward algorithm)**
There are many possible tag sequences: with 2 tags and 3 words there are 2 × 2 × 2 = 8. You could score all 8 and add them up, but with 45 tags and a 20-word sentence that's over a billion trillion trillion sequences. The trick: walk left to right, and at each word keep **one running total per tag**, "the chance of everything so far, ending in this tag". Each new word only needs the previous word's totals. A 20-word sentence then takes a few tens of thousands of small multiplications instead.

**Job 2 — What are the best tags? (the Viterbi algorithm)**
Same left-to-right walk, but at each word keep only **the single best way** to arrive at each tag, plus a note of where it came from. At the end, pick the best final tag and follow the notes backwards. For "fish can swim" this gives *noun, verb, verb*.

**Job 3 — Where do the habits come from? (Baum–Welch)**
If someone hand-tagged thousands of sentences, you just count: how often does a verb follow a noun, how often is a noun the word "fish". But if all you have is untagged text, Baum–Welch does this:

1. **Guess** the habits (even a rough guess).
2. **Soft-count.** For every word, work out how likely each tag is *given the whole sentence*, such as "this 'fish' is 87% noun, 13% verb", and count it as 0.87 of a noun and 0.13 of a verb. Do the same for pairs of neighbouring tags.
3. **Re-estimate** the habits from those soft counts.
4. **Repeat.** Each round, the habits explain the text at least as well as before. Stop when they stop improving.

## Why it matters

- **Language:** taggers built this way label about 96–97 words out of 100 correctly on standard English news text.
- **Speech recognition:** for decades the hidden states were pieces of speech sounds and the observations were short slices of audio. Dictation software and early voice assistants ran on HMMs; around 2012 neural networks took over the "what does this sound like" part, and later fully neural systems replaced the HMM itself.
- **Biology:** in DNA, the hidden states are "inside a gene" vs "between genes", and the observations are the letters A, C, G, T. HMMs find likely genes.
- **Anything sequential with a hidden cause:** a machine wearing out, a market switching between calm and stormy, a person's activity from phone sensor readings.

## The honest caveats

- **Short memory.** Only the previous tag matters. Long-range grammar ("The dogs that the cat chased *are* …") is invisible to it.
- **Each word depends only on its own tag.** The model can't use clues like "this word ends in -ing" unless you build that in.
- **Baum–Welch finds *a* good answer, not *the* best.** Start from a different guess and you can end somewhere else.
- **It doesn't know what the hidden states mean.** Learned without any tagged examples, "state 1" might not line up with "noun" at all; people have to inspect and name the states.
- **Few examples, big trouble.** Trained on one sentence, it simply memorizes that sentence.
