# Transformer (self-attention) — Level 2: ELI10

> **Example problems:** Machine translation (English → German), Text summarization, Speech recognition  ·  **Type:** Supervised / self-supervised — sequence modeling (neural network architecture)  ·  **Guarantee:** No global-optimum guarantee (non-convex training); self-attention costs O(n²·d) time and O(n²) memory per layer for sequence length n
> **Used for:** Modeling sequences by letting every token directly weigh every other token; the backbone of modern language, vision and speech models
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

You want a computer to translate **"The cat sat on the rug because it was tired"** into German. Two things make that hard:

- **Words depend on far-away words.** "It" means the cat, not the rug, and German needs to know that: *die Katze* takes *sie* ("… weil sie müde war"), while *der Teppich* (the rug) would take *er*.
- **Word order changes.** German often puts the verb at the end of a clause, so the translation can't simply go word by word.

Before 2017, the best translators read a sentence **one word at a time**, passing a summary along like a game of telephone. By the end of a long sentence, early words had faded, and the step-by-step reading was slow to train. The **Transformer** (Vaswani and colleagues at Google, 2017, in the paper *"Attention Is All You Need"*) dropped the one-at-a-time reading entirely. Every word looks at every other word directly, all at once.

## The analogy, expanded

Back to the circle of kids, one kid per word. Each kid holds three cards:

- a **question card**: "what am I looking for?" (*"sat"* asks: "who's doing the sitting?")
- a **label card**: "what do I have to offer?" (*"cat"* says: "I'm a noun, an animal")
- a **content card**: the actual information it shares if someone listens.

Each kid compares its question with everyone's label. A good match means "listen to that kid a lot"; a bad match means "mostly ignore". Then the kid mixes everyone's content cards in those proportions, and that mix becomes its new, better-informed understanding of itself. That's **self-attention**.

Do it again with the new understandings, and again, layer after layer (6 layers in the original model). Each kid also has **several pairs of eyes** ("heads"): one may look for the subject, another for the next word, another for a pronoun's partner.

## The plain walk-through

1. **Turn words into numbers.** Each word (or word piece) becomes a list of numbers. Add a "seat number" pattern to each, so the model knows the order; otherwise "dog bites man" and "man bites dog" would look the same.
2. **Encoder: understand the English.** Run several rounds of self-attention, each followed by a small calculation applied to every word separately. Afterwards, every English word "knows" about the words that matter to it.
3. **Decoder: write the German, one word at a time.** Start with a "begin" signal. At each step the decoder:
   - looks at the German words it has already written (but never at future ones; no peeking),
   - looks back at the English words, focusing on the ones relevant right now (**cross-attention**: about to write "Katze", it focuses on "cat"),
   - picks the most likely next German word.
4. **Stop** when it writes an "end" signal.
5. **Training:** show it millions of English–German sentence pairs (about 4.5 million for the original), and nudge all its numbers so that the correct next German word gets a higher probability each time. Because every position is computed at once, a graphics card can train on a whole sentence in parallel.

## Why it matters

- **Long-range connections are one step away.** "It" can link to "cat" directly, however many words apart they are.
- **Fast to train.** Everything in a layer happens in parallel, so Transformers use modern chips well. The original base model trained in about **12 hours on 8 GPUs** and beat earlier translation systems.
- **It became the backbone of modern AI.** The same building block, with small changes, powers chatbots (GPT), search and reading-comprehension models (BERT), image models (Vision Transformer), speech recognizers, and image–text models (CLIP). Several of those are later entries in this list.
- **It scales.** Make it bigger and feed it more data, and it keeps getting better for a long way. That's the main reason today's large language models exist.

## The honest caveats

- **Long inputs get expensive.** Every word looks at every other word, so doubling the length makes the looking **four times** the work. A 100 000-word document is a problem, and a lot of research tries to fix that.
- **It needs a lot of data and computing power.** Small datasets are often better served by simpler models.
- **Order isn't built in.** It has to be added with position patterns, and models can struggle with inputs longer than any they trained on.
- **Fluent isn't the same as correct.** A translation can read beautifully and still drop a "not" or invent a detail.
- **Hard to see inside.** Attention weights show where it "looked", but that's only a partial explanation of why it chose a word.
