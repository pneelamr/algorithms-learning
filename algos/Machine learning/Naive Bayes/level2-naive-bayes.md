# Naive Bayes — Level 2: ELI10

> **Example problems:** Spam filtering, Document / sentiment classification, Medical diagnosis from symptoms  ·  **Type:** Supervised — probabilistic classification (generative)  ·  **Guarantee:** Closed-form fit in one pass, O(nd); Bayes-optimal only if features are conditionally independent given the class
> **Used for:** Fast probabilistic classification with many features, especially text
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

Every day your inbox has to decide **spam or not spam?** for each new message. You already have a big pile of old emails that people marked as one or the other. Naive Bayes learns from that pile by doing almost nothing but **counting words**, and then gives each new email a probability of being spam.

## The analogy, expanded

Think of the detective with two notebooks: one for **spam**, one for **real mail**.

- **Learning = filling the notebooks.** Go through the old spam and tally every word: "free" appeared 300 times, "meeting" twice. Do the same for real mail: "meeting" 250 times, "free" 20 times. Also note how common each kind is overall: maybe 40% of all mail is spam.
- **Judging a new email = weighing the clues.** For each word in the new email, ask: "Is this word more typical of the spam notebook or the real-mail notebook, and by how much?" "Free" is 15 times more typical of spam, so it pushes hard toward spam. "Meeting" pushes toward real mail. A word like "the" appears equally in both and pushes neither way.
- **Combine.** Start from how common spam is overall, then let each word multiply the odds up or down. Whichever side ends up stronger wins, and the final balance gives a percentage.

The **naive** part: the detective treats every word as a separate, independent clue. In real life "free" and "prize" often travel together, so seeing both is not really two separate pieces of evidence. The detective counts them as two anyway. That's an over-simplification, and it makes the percentages too extreme, but it usually doesn't change *which* side wins.

The name comes from **Bayes' rule**, a 250-year-old recipe for updating a belief when you see new evidence: start with how likely something was before (the *prior*), then adjust by how well each piece of evidence fits.

## The plain walk-through

1. **Collect labelled emails**, spam and real.
2. **Count how common each class is.** For example 3 spam out of 7 emails.
3. **Count every word in each class.** One table of word counts for spam, one for real mail.
4. **Turn counts into "how typical" numbers**: the fraction of spam words that are "free", the fraction of real-mail words that are "free", and so on.
5. **Patch the zeros.** If "lunch" never appeared in spam, its fraction is zero, and one zero would make any email containing "lunch" impossible as spam, however spammy the rest is. So add 1 to every count first (*smoothing*), so nothing is ever completely impossible.
6. **For a new email**, multiply: (how common spam is) × (how typical each of its words is in spam). Do the same for real mail.
7. **Compare the two totals.** Bigger one wins. Divide each by their sum to get percentages.

## Why it matters

- **It's ridiculously fast.** Training is one pass of counting, so millions of emails take seconds, and adding new emails just means updating counts.
- **It works with very little data.** A few hundred labelled emails already give a decent filter, where fancier methods would still be guessing.
- **It handles huge vocabularies.** Tens of thousands of different words is no problem, because each word is just its own little count.
- **It was the first great spam filter.** Statistical spam filtering took off in the early 2000s with exactly this kind of word-counting, and it's still a standard baseline for sorting text: news topics, positive/negative reviews, support tickets.
- **You can read it.** You can list the words that push hardest toward spam and check whether they make sense.

## The honest caveats

- **Clues aren't really independent.** Counting "free" and "prize" as separate evidence double-counts, so Naive Bayes is often *overconfident*: it says 99.9% when 90% would be honest. Its yes/no answers are better than its percentages.
- **Word order is ignored.** "Not free" and "free, not" look the same. So does "I am *not* happy" vs "I am happy, *not*…".
- **The patching amount matters.** How much you add to each count (1, or 0.1, …) changes the answers for rare words.
- **Spammers adapt.** Writing "fr3e" or hiding text in images dodges the counts, and a filter that isn't retrained falls behind.
- **Other methods often win with lots of data.** With plenty of examples, logistic regression or neural networks usually classify text more accurately. Naive Bayes shines when data is small or speed matters most.
