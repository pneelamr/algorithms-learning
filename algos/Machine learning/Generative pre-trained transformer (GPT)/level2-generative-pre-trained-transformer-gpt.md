# Generative pre-trained transformer (GPT) — Level 2: ELI10

> **Example problems:** Text generation (next-word prediction), Code completion, Few-shot classification by prompting  ·  **Type:** Self-supervised — autoregressive language modeling (pretraining)  ·  **Guarantee:** No global-optimum guarantee; next-token loss falls as a power law in parameters, data and compute (empirical scaling laws, Kaplan et al. 2020); generating n tokens takes n sequential forward passes
> **Used for:** Pretraining a decoder-only transformer on next-token prediction, then fine-tuning or prompting it for downstream tasks
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

Can a computer learn to **write**, without anyone teaching it grammar, spelling or facts one by one?

GPT's answer is surprisingly simple: give it a huge pile of ordinary text and one job, **"guess the next word"**, and let it practise billions of times. The name says how:

- **Generative:** it produces new text.
- **Pre-trained:** it learns first from a giant pile of general text, before anyone points it at a particular job.
- **Transformer:** the kind of machine it's built from (an earlier entry in this list), the kind where every word can "look back" at every earlier word.

## The analogy, expanded

Think of the "what word comes next?" game again. To be *really* good at it, you need to know a lot:

- "The cat sat on the …" needs **everyday sense**: cats sit on mats, not on clouds.
- "She picked up the keys and put **them** …" needs **grammar**: "them", not "it".
- "The capital of France is …" needs **facts**: Paris.
- "2 + 3 = …" needs a little **arithmetic**.

Nobody gives GPT a list of these rules. It just keeps guessing and checking against real text, and the knowledge it needs to guess well soaks in. Getting good at the one simple game forces it to pick up many skills along the way.

## The plain walk-through

**Part 1: practice (pre-training)**

1. **Collect text.** Books, web pages, articles: billions of words.
2. **Chop it into pieces.** Words, or common bits of words (so "unhappiness" might become "un", "happi", "ness"). These pieces are called **tokens**.
3. **Turn every sentence into quiz questions for free.** "The cat sat on the mat" gives five questions: after "The", what's next? After "The cat"? After "The cat sat"? And so on. The answers are already in the text, so no person has to write labels.
4. **Guess, check, adjust.** For each question the machine spreads its belief over every possible next word ("mat 63%, rug 23%, …"). If the real word got a low share, its millions of internal knobs are nudged so that next time it gets a bigger share.
5. **Repeat on mountains of text.** After enough practice, its guesses become very good.

**Part 2: writing (generation)**

6. **Start with a prompt:** "Once upon a time".
7. **Guess the next word**, usually by picking from the likely ones with a little randomness, so the story isn't the same every time.
8. **Add it to the end and guess again.** The text grows one token at a time until it reaches a stopping point.

**Part 3: using it for a job**

9. **Fine-tune it:** practise a bit more on examples of one job, such as answering customer questions.
10. **Or just ask it with examples (prompting):** write "great movie → positive, boring plot → negative, loved it →" and see whether it continues with "positive" or "negative". Large GPTs can pick up the pattern from a few examples without any extra practice.

## Why it matters

- **One model, many jobs.** The same trained model can write stories, summarize, translate, answer questions and finish code, because all of these can be phrased as "continue this text".
- **No hand labelling.** The training questions come free from the text itself, so it can learn from far more data than any labelled dataset.
- **Bigger keeps getting better.** Researchers found that making the model, the data and the computing time larger lowers its guessing error in a smooth, predictable way. That's why GPT-1 (2018), GPT-2 (2019) and GPT-3 (2020) each grew roughly ten to a hundred times bigger than the one before.
- **Code too.** Code is text. GPT-style models trained on code power autocomplete tools that suggest the next lines while a programmer types.
- **It's the base of chatbots.** ChatGPT and similar assistants start as a GPT-style model and then get extra training to follow instructions and be helpful (see *Reinforcement learning from human feedback* later in this list).

## The honest caveats

- **It predicts likely text, not true text.** If a false sentence *sounds* likely, it can write it confidently. This is called **hallucination**.
- **It only knows what was in its practice pile.** Events after its training data was collected are unknown to it, and it soaks up mistakes and unfair views that are in the text too.
- **Writing is one word at a time.** A 500-word answer needs hundreds of passes through a huge machine, which is slow and costly.
- **It has a limited memory window.** It can only look back over a fixed amount of recent text (GPT-3: about 2,000 tokens).
- **Training is enormously expensive.** The biggest models need thousands of specialized chips running for weeks.
