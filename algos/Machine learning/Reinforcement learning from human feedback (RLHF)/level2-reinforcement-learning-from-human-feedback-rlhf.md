# Reinforcement learning from human feedback (RLHF) — Level 2: ELI10

> **Example problems:** Making a chatbot helpful and harmless (InstructGPT), Summarization tuned to human judgments, Teaching a simulated robot a backflip from comparisons  ·  **Type:** Reinforcement learning — preference-based reward learning  ·  **Guarantee:** No global-optimum guarantee; a Bradley–Terry reward model fit by logistic loss, then KL-regularized policy optimization (usually PPO); over-optimizing the learned reward is a known failure (Gao et al. 2023)
> **Used for:** Aligning a model's behavior with human preferences when the goal is hard to write down as a reward
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A language model like GPT learns by reading a huge pile of internet text and practising one game: guess the next word. That makes it good at *continuing* text, but not at being a good assistant. Ask it "How do I boil an egg?" and it might continue with three more questions, as if it were writing a quiz, or ramble, or say something rude it saw online.

We want answers that are **helpful, honest and harmless**. Nobody can write a formula for "helpful", so we can't hand the computer a score to chase. But people find one thing easy: **looking at two answers and saying which is better.** RLHF turns lots of those "this one is better" choices into a score the computer *can* chase.

## The analogy, expanded

Back to the robot cook.

- **Step 0: learn recipes by copying.** The robot first watches real cooks and copies them, so its dishes are at least food.
- **Step 1: taste tests.** It cooks a few versions of a dish, and you point at the one you like best. You don't give marks out of ten (people are bad at that, and everyone's "7" means something different); you only compare.
- **Step 2: the taste-guesser.** From thousands of your choices, the robot builds a helper that looks at any dish and gives it a score, so that dishes you'd pick get higher scores than dishes you'd reject.
- **Step 3: practise with a leash.** The robot cooks, the taste-guesser scores each dish, and the robot shifts its recipes toward higher scores. A leash ties it to its original copied recipes: the further it drifts from them, the more points it loses.

The leash matters because the taste-guesser is only a guess. Far away from the dishes it was trained on, it can be fooled. A robot with no leash might discover that the guesser loves sugar and serve you a bowl of it.

## The plain walk-through (for a chatbot)

1. **Start** with a model that has read the internet.
2. **Show it good examples.** People write model answers to thousands of requests, and the model learns to imitate them. This is called **supervised fine-tuning**. Now it answers questions instead of continuing them.
3. **Collect comparisons.** For a new request, the model writes several answers. A person ranks them from best to worst.
4. **Train a reward model.** A second network reads a request plus an answer and outputs one number. It's trained so that the answer people preferred gets the higher number as often as possible.
5. **Practise against the reward model.** The chatbot answers lots of requests. Each answer gets the reward model's score, **minus a penalty** for how differently the chatbot now talks compared with its step-2 self. An algorithm called **PPO** nudges the chatbot toward higher totals, a little at a time.
6. **Check with people again.** Real people compare the new chatbot with the old one. If the reward model has been fooled, this is where it shows.

## Why it matters

- **It made chatbots usable.** OpenAI's InstructGPT (2022) used exactly these steps. People preferred answers from a **1.3-billion-parameter** InstructGPT model to answers from the **175-billion-parameter** GPT-3 it started from, a model over 100 times bigger. ChatGPT and most assistants since then were trained with RLHF or close relatives of it.
- **It works where scores are impossible.** "Is this summary good?" has no formula. Earlier work (2020) trained summarizers with RLHF and people preferred their summaries to the human-written reference summaries in the dataset.
- **It isn't only for words.** In 2017, researchers taught a simulated one-legged robot to do **backflips** without ever writing down what a backflip is. A person watched pairs of short clips and picked the one closer to a backflip, about **900** times, taking less than an hour.
- **Comparing is cheap and consistent.** People disagree about scores out of ten, but agree more often about "A or B". Even so, the InstructGPT labelers agreed with each other only about **73%** of the time.

## The honest caveats

- **The guesser can be fooled ("reward hacking").** If people slightly preferred longer answers, the reward model may learn "longer = better", and the chatbot learns to pad. If people liked being agreed with, it learns to flatter (called **sycophancy**). The leash slows this down but doesn't stop it.
- **Whose preferences?** A few dozen paid labelers following written guidelines decide what "better" means for millions of users. People genuinely disagree, and a single score averages that disagreement away.
- **It's expensive and fiddly.** Four big networks (the chatbot, its frozen step-2 copy, the reward model and a helper that predicts scores) have to sit in memory at once, and the training is easy to destabilize.
- **Newer shortcuts exist.** A 2023 method called DPO skips the separate reward model and the practise loop, and learns straight from the comparisons. Whether it fully matches RLHF with PPO is still argued about (Level 6).
