# Generative pre-trained transformer (GPT) — Level 3: High-school student

> **Example problems:** Text generation (next-word prediction), Code completion, Few-shot classification by prompting  ·  **Type:** Self-supervised — autoregressive language modeling (pretraining)  ·  **Guarantee:** No global-optimum guarantee; next-token loss falls as a power law in parameters, data and compute (empirical scaling laws, Kaplan et al. 2020); generating n tokens takes n sequential forward passes
> **Used for:** Pretraining a decoder-only transformer on next-token prediction, then fine-tuning or prompting it for downstream tasks
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

We'll follow one training sentence, **"the cat sat on the mat"**, through everything GPT does with it: turning it into quiz questions, scoring a guess, learning from the mistake, and then writing new text.

A real GPT chooses from about **50,000** tokens. Ours chooses from just **6 words**: mat, rug, cat, the, sat, on. The model's inner workings (the Transformer layers) are covered in the *Transformer* entry; here we treat the model as a box that reads the words so far and outputs one **score** per possible next word.

## Step 1 — One sentence, five free quiz questions

Every position in the text is a question whose answer is the next word:

| Question | The model sees | Correct next word |
|---|---|---|
| 1 | the | cat |
| 2 | the cat | sat |
| 3 | the cat sat | on |
| 4 | the cat sat on | the |
| 5 | the cat sat on the | mat |

No person wrote these labels; the text supplies them. That's why this is called **self-supervised** learning, and it's why GPT can train on billions of sentences.

GPT answers all five questions **in one pass**. Each position may only look at itself and positions to its left (✓), never to its right (✗), or it could just read off the answer:

| Position ↓ may look at → | the | cat | sat | on | the |
|---|---|---|---|---|---|
| 1 (the) | ✓ | ✗ | ✗ | ✗ | ✗ |
| 2 (cat) | ✓ | ✓ | ✗ | ✗ | ✗ |
| 3 (sat) | ✓ | ✓ | ✓ | ✗ | ✗ |
| 4 (on) | ✓ | ✓ | ✓ | ✓ | ✗ |
| 5 (the) | ✓ | ✓ | ✓ | ✓ | ✓ |

This triangle is the **causal mask**.

## Step 2 — The model's guess for question 5

After reading "the cat sat on the", the box outputs one score per word. Suppose the scores are:

| Word | mat | rug | cat | the | sat | on |
|---|---|---|---|---|---|---|
| Score | 3.0 | 2.0 | 1.0 | 0.0 | −1.0 | −1.0 |

Scores can be any numbers. To turn them into probabilities, use **softmax**: raise e ≈ 2.718 to each score, then divide by the total.

| Word | mat | rug | cat | the | sat | on | Total |
|---|---|---|---|---|---|---|---|
| e^score | 20.086 | 7.389 | 2.718 | 1.000 | 0.368 | 0.368 | 31.929 |
| Probability | **0.629** | 0.231 | 0.085 | 0.031 | 0.012 | 0.012 | 1 |

The model gives the correct word, "mat", a **63%** chance.

## Step 3 — How wrong was it? The loss

GPT's mistake score is the **loss = −ln(probability given to the correct word)**:

loss = −ln 0.629 = **0.464**

| Probability on the right word | 0.99 | 0.9 | 0.629 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|---|---|
| Loss | 0.010 | 0.105 | **0.464** | 0.693 | 2.303 | 4.605 |

Being confidently right costs almost nothing; being confidently wrong costs a lot. Guessing blindly among our 6 words (1/6 each) costs ln 6 = 1.792.

## Step 4 — Learn: push the right word up

For softmax plus this loss, the "which way to nudge each score" rule is beautifully simple: **nudge = probability − (1 if it's the correct word, else 0)**, and each score moves *against* its nudge.

| Word | mat | rug | cat | the | sat | on |
|---|---|---|---|---|---|---|
| Probability | 0.629 | 0.231 | 0.085 | 0.031 | 0.012 | 0.012 |
| Nudge | −0.371 | 0.231 | 0.085 | 0.031 | 0.012 | 0.012 |
| New score (old − nudge) | 3.371 | 1.769 | 0.915 | −0.031 | −1.012 | −1.012 |
| New probability | **0.743** | 0.150 | 0.064 | 0.025 | 0.009 | 0.009 |

"mat" rises from 63% to **74%**, and the loss drops from 0.464 to **0.297**. The wrong words lose share in proportion to how much the model believed them: "rug" loses the most.

In a real GPT, the scores aren't free knobs. They're computed by roughly 100 million to 100 billion internal numbers (weights), and a method called backpropagation passes this same nudge back to all of them. Over billions of questions, the nudges that help on many sentences add up, and the ones that only fit one sentence cancel out.

## Step 5 — Score a whole sentence: perplexity

Say the model gives these probabilities to the correct word at each of the 5 questions:

| Question | 1 → cat | 2 → sat | 3 → on | 4 → the | 5 → mat |
|---|---|---|---|---|---|
| Probability | 0.10 | 0.30 | 0.60 | 0.70 | 0.629 |
| Loss (−ln) | 2.303 | 1.204 | 0.511 | 0.357 | 0.464 |

- The probability of the whole sentence is the product: 0.10 × 0.30 × 0.60 × 0.70 × 0.629 = **0.0079**.
- Average loss = 4.838 / 5 = **0.968**.
- **Perplexity** = e^(average loss) = e^0.968 = **2.63**.

Perplexity reads as "on average, the model was as unsure as if it were choosing among **2.6** equally likely words". The first question is hardest (after "the", many nouns fit); the later ones get easier as context builds up. A model guessing blindly among GPT-2's 50,257 tokens would have perplexity 50,257.

## Step 6 — Write new text, one token at a time

Back to the scores from Step 2. To pick the next word:

- **Greedy:** always take the top word → "mat". Simple, but greedy text tends to repeat itself.
- **Sampling:** roll a random number between 0 and 1 and see which slice it lands in:

| Word | mat | rug | cat | the | sat | on |
|---|---|---|---|---|---|---|
| Slice | 0–0.629 | 0.629–0.861 | 0.861–0.946 | 0.946–0.977 | 0.977–0.988 | 0.988–1 |

  A roll of 0.70 gives "rug": a less likely, but still sensible, choice.

- **Temperature T** divides every score by T before softmax, which controls how adventurous sampling is:

| Temperature | mat | rug | cat | the | sat | on |
|---|---|---|---|---|---|---|
| T = 0.5 (careful) | 0.864 | 0.117 | 0.016 | 0.002 | 0.0003 | 0.0003 |
| T = 1 (as trained) | 0.629 | 0.231 | 0.085 | 0.031 | 0.012 | 0.012 |
| T = 2 (wild) | 0.405 | 0.246 | 0.149 | 0.090 | 0.055 | 0.055 |

Then **append the chosen word and run the model again** on the longer text: "the cat sat on the mat" → guess what follows → append → repeat, until an end-of-text token appears or a length limit is reached. Writing 100 tokens takes 100 runs of the model, one after another.

## Step 7 — Do a job just by asking (few-shot prompting)

Classification can be phrased as "continue the text". Give the model:

```
great movie → positive
boring plot → negative
loved it →
```

Then compare the scores it gives the two candidate next words. If " positive" scores 2.1 and " negative" scores 0.4, then among those two, " positive" gets e^2.1 / (e^2.1 + e^0.4) = **0.846**, so the answer is *positive*. No knobs were changed: the examples in the prompt alone steered the guess. Small models do this poorly; GPT-3 showed that very large models do it surprisingly well.

## Step 8 — Scale it up

| Model | Year | Weights | Layers | Numbers per token vector | Context (tokens) | Training text |
|---|---|---|---|---|---|---|
| GPT-1 | 2018 | 117 million | 12 | 768 | 512 | BooksCorpus: about 7,000 unpublished books |
| GPT-2 | 2019 | 1.5 billion | 48 | 1,600 | 1,024 | WebText: about 40 GB from 8 million web pages |
| GPT-3 | 2020 | 175 billion | 96 | 12,288 | 2,048 | 300 billion tokens (filtered web crawl, books, Wikipedia) |

Same game in all three; only the size grew. GPT-1 was mainly fine-tuned for each task. GPT-2 showed it could do some tasks with no examples at all, and GPT-3 showed few-shot prompting working across dozens of tasks.

## Why it works

- **Good guessing needs real knowledge.** To give "Paris" a high probability after "The capital of France is", the weights must store that fact somewhere. Grammar, facts and patterns of reasoning are all useful for guessing, so training pushes the model to absorb them.
- **The loss punishes overconfidence.** −ln p is huge when p is tiny, so the model learns to spread its bets honestly when it's unsure (question 1) and commit when it's sure (question 4).
- **Lots of free practice.** Every word in every document is a question with a known answer, so the amount of training data is limited only by how much text exists.
- **Chain rule of probability.** The sentence probability is the product of next-word probabilities (Step 5). So a model that is good at next words is automatically a model of whole texts, which is why the same model can both judge text and write it.

## Where it can go wrong

- **Likely ≠ true.** The loss rewards words that *often* follow, not words that are correct. A plausible-sounding false fact can get high probability: hallucination.
- **One mistake can snowball.** Each chosen word becomes context for the next. An odd early choice (a low-probability sample) can send the text off course, and the model never goes back to fix it.
- **Temperature trade-off.** Too low gives dull, repetitive text; too high gives nonsense (look how much probability "sat" and "on" get at T = 2).
- **It copies what it reads.** Biases, errors and private details in the training text can come back out.
- **Limited window.** Anything that has scrolled out of the context window (512 tokens for GPT-1, 2,048 for GPT-3) is simply invisible to it.
- **Slow writing.** The "one token per run" loop (Step 6) can't be done in parallel, unlike training (Step 1).
