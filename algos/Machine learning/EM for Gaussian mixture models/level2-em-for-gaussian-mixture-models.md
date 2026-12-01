# EM for Gaussian mixture models — Level 2: ELI10

> **Example problems:** Separating overlapping populations (e.g. heights of two groups), Speaker identification, Background subtraction in video  ·  **Type:** Unsupervised — soft clustering & density estimation  ·  **Guarantee:** Each EM step never decreases likelihood; local optimum only; likelihood is unbounded if a component collapses onto one point (needs regularization)
> **Used for:** Soft clustering and density estimation with overlapping, elliptical clusters
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

Someone hands you a list of adult heights but leaves out who is a man and who is a woman. Draw a bar chart of the heights and you see a lumpy hill with two humps that blur into each other: one hump for each group. Average heights of men and women differ by roughly a dozen centimetres, but each group varies by several centimetres, so the two groups **overlap** a lot.

Questions you'd like to answer anyway:

- Where is the middle of each hump, and how wide is each one?
- What fraction of the people belong to each group?
- For any one person, how likely is it that they come from each group?

A **Gaussian mixture model** describes the data as a mix of bell curves (a "Gaussian" is the mathematician's bell curve). **EM** (short for *Expectation–Maximization*) is the recipe for finding those bell curves when nobody tells you which point came from which curve.

## The analogy, expanded

Back to the playground. There's a chicken-and-egg problem:

- If you **knew which group each child was in**, describing each group would be easy: average the heights in each group, measure the spread, and count the heads.
- If you **knew what each group looked like**, sorting the children would be easy: a 120 cm child is "probably little".

You know neither. EM breaks the loop by **guessing one and fixing the other, back and forth**.

The key twist is that EM **doesn't force a hard choice**. A child right in the overlap gets split, say "70% little, 30% big", and counts as 0.7 of a child in one group and 0.3 in the other. Being honest about doubt makes the fixes smoother and more accurate than sorting everyone hard.

## The plain walk-through

1. **Pick how many groups** you expect. Here, 2.
2. **Guess** each group's bell curve: a middle (centre), a width (how spread out it is) and a share of the crowd (say 50/50).
3. **E-step (Expectation): share out each person.** For each height, ask how well each bell curve explains it. A height near the middle of curve A and far out in curve B's tail is mostly A. Turn that into percentages that add up to 100%.
4. **M-step (Maximization): redraw each curve** using those shares as weights.
   - The new centre is the weighted average height.
   - The new width is the weighted spread.
   - The new share is that curve's total of the percentages, divided by the number of people.
5. **Score the fit.** How likely is the whole list of heights under the new curves? This score **never goes down** from one round to the next.
6. **Repeat** steps 3–5 until the curves hardly move.

At the end you have two bell curves that together reproduce the lumpy hill, and a "which group?" percentage for every person.

## Why it matters

- **Soft clustering.** Unlike k-means, which forces every point into exactly one group, EM gives honest "probably / maybe" answers. That's useful when groups overlap, as heights do.
- **Groups of different shapes.** Each bell can have its own width and, in more dimensions, its own tilt, so EM handles long, slanted or lopsided clusters that k-means splits badly.
- **A full model of the data.** The mixture gives a probability for *any* new value, so it can flag rare, unusual readings, or generate realistic fake data.
- **Speaker identification.** Each person's voice is summarized by a mixture of bell curves over sound features; a new recording is matched to the speaker whose mixture explains it best.
- **Background subtraction in video.** Each pixel keeps a small mixture describing its usual colours (sky, a swaying branch). A colour that fits none of them is probably a moving object.

## The honest caveats

- **You must choose the number of groups.** More bells always fit the data at least as well, so you need a rule that penalizes extra bells.
- **It can get stuck.** EM climbs to the nearest hilltop, not necessarily the highest. People run it from several starting guesses and keep the best.
- **It can cheat.** A bell can shrink onto a single data point and become infinitely tall, which makes the score "infinitely good" and the answer useless. Real code sets a minimum width.
- **It assumes bell shapes.** If a real group is skewed or has two humps of its own, EM will use extra bells to fake it.
- **It finds groups, not names.** The math says "group A" and "group B"; a person decides whether those are men and women, or something else entirely.
