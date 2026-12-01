# Logistic regression — Level 2: ELI10

> **Example problems:** Spam detection, Credit default prediction, Disease diagnosis (yes / no)  ·  **Type:** Supervised — probabilistic classification (linear)  ·  **Guarantee:** Convex negative log-likelihood → global optimum (unique with L2 regularization); unregularized weights diverge on separable data
> **Used for:** Predicting class probabilities with an interpretable linear model; the default baseline for binary classification
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

Your email inbox has to decide, for every new message, **spam or not spam?** Some clues help: the words "free", "winner", "cash", "prize"; a link to a strange website; ALL CAPITAL LETTERS. But no single clue is decisive. Your bank might write "cash" in a real email, and a sneaky spammer might avoid every obvious word.

Logistic regression answers a slightly better question than "spam or not?". It answers **"how likely is this to be spam?"**, with a number between 0% and 100%. Then you choose what to do: send it to the spam folder at 50%, or only at 95% if you really hate losing real emails.

## The analogy, expanded

Think of a **tug-of-war** with a twist.

- Every clue in the email is a team member pulling on the rope. "FREE!!!" pulls hard toward the *spam* side. A message from someone in your contacts pulls toward the *not spam* side. Some clues barely pull at all.
- Each clue has a **strength** (how hard it pulls) that the method learns from old emails that people already labelled.
- The rope's position is the **score**: add up all the pulls. Far toward spam, far toward not-spam, or near the middle.
- Finally a **squasher** turns the score into a percentage. A score far on the spam side becomes something like 99%. A score in the middle becomes 50%. A score far on the other side becomes 1%. No matter how hard everyone pulls, the answer never goes past 0% or 100%. That squasher is an S-shaped curve called the **sigmoid** (or *logistic*) function, and it's where the name comes from.

## The plain walk-through

1. **Collect labelled examples.** Thousands of old emails, each marked spam or not spam by a person.
2. **Turn each email into numbers.** How many money words? Is there a link? How many exclamation marks?
3. **Start with a guess.** Every clue's strength starts at zero, so every email scores 50%: the method knows nothing yet.
4. **Check the guesses against the truth.** For each email, how far off was the percentage? Saying "50%" about a spam email is a bit wrong. Saying "1%" about a spam email is *very* wrong, and gets a much bigger penalty.
5. **Nudge every strength a little** in the direction that shrinks the total penalty. If spam emails tend to have more money words than the model expects, the "money words" strength goes up.
6. **Repeat** steps 4 and 5 many times. The penalty shrinks, then levels off. Because of the way the penalty is built, there is exactly one bottom to reach, so you can't get stuck halfway (Level 4 explains why).
7. **Use it.** A new email arrives: count its clues, add up the pulls, squash to a percentage.

## Why it matters

- **It gives probabilities, not just yes/no.** "70% likely to default on the loan" is more useful to a bank than "will default". You can choose your own cut-off and weigh costs: a missed cancer diagnosis is worse than a false alarm.
- **You can read it.** Each clue's strength says how much it matters and in which direction. "Each extra money word multiplies the odds of spam by about 2.5" is something a person can check and argue with.
- **It's fast and dependable.** Training takes seconds even on millions of emails, and the same data always gives the same answer.
- **It's the baseline.** Before trying something fancy, data scientists fit a logistic regression first. If the fancy method can't beat it, the fancy method isn't worth it.
- **It's the last step of many neural networks.** The final layer of a network that answers yes/no is usually exactly this squasher.

## The honest caveats

- **One straight dividing line.** The tug-of-war just adds pulls, so clues can't team up in complicated ways ("money words are fine *if* the sender is my bank"). You can add such combinations as extra clues by hand, or use a more flexible method like a decision tree or neural network.
- **Perfect data breaks it.** If some clue separates spam from not-spam perfectly in the training emails, the method wants to become infinitely sure, and the strengths grow forever. A small penalty on big strengths (called *regularization*) fixes this, and every practical tool adds one by default.
- **Clues that copy each other** (counting "FREE" and "free" separately) confuse the strengths: the method can't tell which one deserves the credit.
- **It learns from the past.** Spammers change their tricks, so the model needs retraining with fresh examples.
