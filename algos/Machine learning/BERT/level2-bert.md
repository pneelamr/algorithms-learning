# BERT — Level 2: ELI10

> **Example problems:** Sentiment classification of reviews, Question answering (SQuAD), Named-entity recognition  ·  **Type:** Self-supervised — masked language modeling (pretraining + fine-tuning)  ·  **Guarantee:** No global-optimum guarantee; O(n²·d) per layer like any transformer encoder; fine-tuning adds only a small output layer
> **Used for:** Pretraining a bidirectional transformer encoder on masked-word prediction, then fine-tuning it for language-understanding tasks
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A website has thousands of movie reviews, and you want a computer to sort them into **positive** and **negative**. You could label a few thousand by hand and train a model on just those. But a few thousand reviews isn't much to learn English from: the model won't know that "superb" means the same as "great", or that "not bad" is actually praise.

BERT's idea (Google, 2018): **first let the computer learn English in general from huge amounts of unlabelled text, then teach it the specific job with a small labelled set.** BERT stands for **B**idirectional **E**ncoder **R**epresentations from **T**ransformers: it reads in both directions and turns each word into a list of numbers that captures its meaning in context.

## The analogy, expanded

The fill-in-the-blank game is the heart of it. Compare two ways of playing:

- **Reading left to right only** (like GPT, the previous entry): "The movie was ___". It could be great, awful, long, French… you can't tell yet.
- **Reading both sides** (BERT): "The movie was ___, I loved it". The words *after* the blank settle it: great.

Seeing both sides makes BERT much better at *understanding* sentences. The trade-off: since it peeks at words on both sides, it isn't built to write text one word at a time the way GPT does.

A second practice game teaches it how sentences connect: given two sentences, **did the second one really come right after the first**, or was it pulled from somewhere random?

## The plain walk-through

**Part 1: learn English (pre-training)**

1. **Gather lots of plain text.** The original BERT used English Wikipedia plus the same collection of unpublished books that GPT-1 learned from: roughly 3.3 billion words, with no labels.
2. **Chop words into pieces.** Common words stay whole; rare ones are split into familiar parts (something like "unwatchable" → "un", "##watch", "##able"), so no word is ever completely unknown.
3. **Hide some words.** In every passage, pick about **15%** of the pieces. Most of the picked ones are replaced by a special [MASK] blank; a few are swapped for a random word, and a few are left alone, so BERT can never be sure which words to trust.
4. **Guess the hidden words** using everything on both sides, check the guesses, and nudge BERT's millions of internal numbers so the right words get more likely next time.
5. **Play the "does sentence B follow sentence A?" game** at the same time.
6. **Repeat for days** on special chips. After this, BERT turns every word into a rich list of numbers that reflects its meaning *in this sentence* ("bank" by a river vs "bank" with money).

**Part 2: learn the job (fine-tuning)**

7. **Add a tiny new layer on top.** Every input starts with a special [CLS] token, whose final numbers act as a summary of the whole text. The new layer reads that summary and says "positive" or "negative".
8. **Train on a modest labelled set** of reviews for a few passes. All of BERT gets slightly adjusted, but most of what it knows was already there.
9. **Use it:** feed in a new review, read off positive or negative.

The same pre-trained BERT can be fine-tuned for other jobs: finding the answer to a question inside a paragraph, or tagging each word as a person, place or organization.

## Why it matters

- **Big jump in accuracy.** In 2018 BERT set new records on eleven language-understanding tests at once, including question answering and sentiment.
- **Less labelled data needed.** Because BERT already knows English, a few thousand examples go a long way.
- **One model, many jobs.** The same pre-trained model, with a small different top layer, handles classification, question answering and word tagging.
- **It changed search.** Google announced in 2019 that it was using BERT to understand search queries better, especially small words like "to" and "for" that change the meaning.
- **It's still everywhere.** Smaller and improved versions of BERT are widely used for search ranking, spam filtering, sorting support tickets and turning sentences into numbers that can be compared, because they're much cheaper to run than giant chatbots.

## The honest caveats

- **It doesn't write.** BERT understands and labels text; generating new text is GPT's job.
- **Short memory.** It reads at most 512 word pieces at a time, so long documents must be cut up.
- **It needs fine-tuning for each job.** Unlike a large GPT, you can't usually just *ask* it to do a new task.
- **Pre-training is expensive.** The original took 4 days on 16 to 64 special Google chips. (Fine-tuning is cheap.)
- **It learns the habits of its text.** Stereotypes and errors in Wikipedia and books can end up in its numbers.
- **Some tricks fool it.** It can latch onto shortcuts, such as certain words that often appear in negative reviews, instead of truly reading the sentence.
