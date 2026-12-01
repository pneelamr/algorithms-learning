# AdaBoost — Level 2: ELI10

> **Example problems:** Face detection (Viola–Jones), Binary classification with decision stumps, Spam filtering  ·  **Type:** Supervised — boosting (sequential ensemble of weak learners)  ·  **Guarantee:** Training error ≤ exp(−2γ²T) if every weak learner beats chance by γ (Freund–Schapire 1997); sensitive to label noise
> **Used for:** Combining many weak learners into a strong classifier by reweighting misclassified examples
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A camera wants to draw a box around every face in the picture. It slides a small square window across the photo, thousands of positions, and for each one asks: **face or not a face?**

Faces have simple light-and-dark patterns. The band across the eyes is usually darker than the cheeks below it, and the bridge of the nose is usually brighter than the eyes on either side. A rule that checks just one such pattern, like "eye band darker than cheeks by at least this much", is quick but **weak**. Sunglasses, shadows, a tilted head or a patterned wallpaper fool it constantly. It's only a bit better than guessing.

**AdaBoost** ("adaptive boosting") turns a pile of weak rules like this into one strong, accurate detector.

## The analogy, expanded

Think of studying for a test with a stack of flashcards.

- **First pass:** you go through all the cards and get some wrong.
- **Second pass:** you don't study every card equally. You put the ones you got wrong **on top and study them more**.
- **Each new pass** focuses on whatever is still being missed.

AdaBoost does that, but instead of one student getting better, it hires a **new simple rule-maker each pass**. Each new rule-maker sees the training pictures with the hard ones made "heavier", so it is pushed to find a rule that handles the cases the earlier rules got wrong. At the end, every rule votes, and rules that were more accurate get **louder votes**.

## The plain walk-through

1. **Collect labelled examples**: little windows marked "face" or "not a face".
2. **Give every example the same importance** to start (a weight, like a share of attention).
3. **Find the best simple rule** for the current weights. A typical simple rule is a **decision stump**: one measurement, one cut-off ("nose-bridge contrast above 5 → face"). "Best" means the smallest total weight of examples it gets wrong.
4. **Give that rule a voting strength.** The fewer weighted mistakes it makes, the louder its vote. A rule that's barely better than a coin flip gets almost no say.
5. **Reweight the examples.** Make the ones this rule got wrong heavier and the ones it got right lighter. AdaBoost picks the amounts so that, afterwards, the examples it just got wrong hold **exactly half** of all the weight. The next rule can't ignore them.
6. **Repeat** steps 3–5 for as many rounds as you like.
7. **Final answer:** add up all the rules' votes (each weighted by its strength). Positive total means face, negative means not a face.

In the Level 3 worked example, no single rule gets better than 8 out of 10 windows right. Three rounds of AdaBoost combine three rules that together get all 10 right.

## Why it matters

- **Real-time face detection.** In 2001 Paul Viola and Michael Jones used AdaBoost to pick a few hundred useful light/dark rectangle patterns out of more than 100,000 candidates. They arranged them so that the first, cheapest rules throw out most "obviously not a face" windows immediately, and only promising windows face the longer list of rules. It found faces in video in real time on an ordinary computer of the day, and that design ran in digital cameras for years.
- **It works with almost any simple rule.** Stumps, tiny trees, keyword checks for spam ("contains *free money*"): if a rule is even slightly better than guessing on weighted data, AdaBoost can use it.
- **Few settings to fiddle with.** Mainly: what kind of simple rule, and how many rounds.
- **It tells you what mattered.** The chosen rules and their strengths show which measurements were most useful.
- **It started a family.** Gradient boosting (later in this registry), which powers many of today's best systems on spreadsheet-style data, grew directly out of AdaBoost.

## The honest caveats

- **Wrong labels poison it.** If a training window is labelled "face" by mistake, every rule gets it wrong, so its weight keeps growing. Later rules bend over backwards to fit that one bad example. In the Level 3 example, one mislabelled window makes AdaBoost carve out a little "face island" around it within 10 rounds.
- **It needs rules that beat guessing.** If no simple rule does better than a coin flip on the reweighted examples, AdaBoost stops making progress.
- **One rule after another.** Each round depends on the previous one, so the rounds can't be trained side by side the way the trees of a random forest can.
- **More rounds isn't automatically better.** It often keeps improving long after it gets every training example right (Level 5 explains why), but on noisy data too many rounds can overfit. People check on held-out examples when to stop.
