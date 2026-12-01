# k-nearest neighbors — Level 2: ELI10

> **Example problems:** Iris flower classification, Handwritten digit recognition, Item / user similarity for recommendations  ·  **Type:** Supervised — classification & regression (instance-based)  ·  **Guarantee:** No training step; asymptotic 1-NN error ≤ 2 × Bayes error (Cover–Hart 1967); consistent if k→∞ and k/n→0
> **Used for:** Predicting from the majority vote or average of the closest labeled examples; a simple, assumption-light baseline
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A botanist measured **150 iris flowers** and wrote down the species of each one: setosa, versicolor or virginica. For every flower they also recorded 4 numbers: petal length, petal width, sepal length and sepal width (sepals are the leaf-like parts under the petals).

Now someone hands you a **new** iris with no label, just its 4 measurements. Which species is it?

k-nearest neighbors (k-NN for short) answers with a rule you already use in everyday life: **look at the k labeled flowers whose measurements are closest to the new one, and pick the species most of them have.** The "k" is just how many neighbors you ask: 1, 3, 5, or some other number you choose.

## The analogy, expanded

Think of moving to a new town and wondering what the people on your street like to eat. You don't need a theory of food. You ask your **nearest neighbors**: if 4 of the 5 closest houses love tacos, tacos are a good guess for your street.

- **Asking only 1 neighbor** is risky. Maybe that one house is the odd one out.
- **Asking 5 neighbors** smooths out the odd ones: one strange house gets outvoted.
- **Asking the whole town** is useless. You just get the town's favourite food, and your street no longer matters.

For flowers, "nearby" doesn't mean nearby on a map. Put each flower on a chart with petal length across and petal width up. Each flower becomes a dot, and flowers with similar measurements are dots that sit close together. That's the "street" k-NN looks at.

## The plain walk-through

1. **Keep every labeled example.** There's no studying step. The 150 measured flowers with their species *are* the model.
2. **A new flower arrives.** Write down its measurements.
3. **Measure how far it is from every stored flower.** Use ordinary straight-line distance on the chart, the kind you'd measure with a ruler.
4. **Pick the k closest ones.** For example, the 5 stored flowers with the smallest distances.
5. **Let them vote.** Each neighbor votes for its own species. The species with the most votes wins.
6. **For a number instead of a category,** such as predicting a house price, take the **average** of the neighbors' values instead of a vote.

On the iris flowers this works very well. If you hide each flower in turn and ask its neighbors among the other 149, k-NN with all 4 measurements names the right species **about 95 to 97 times out of 100** for any k from 1 to 9. The few mistakes happen where versicolor and virginica overlap; some real flowers of those two species have *identical* petal measurements, so no method can get every one right from petals alone.

## Why it matters

- **Nothing to fit.** Adding a new labeled example is instant: just store it. There's no retraining.
- **Few assumptions.** k-NN doesn't assume the groups are separated by a straight line, or that the data follows a bell curve. If similar things tend to have similar labels, it works.
- **Explainable answers.** "We said virginica because these 5 very similar flowers were virginica" is an explanation anyone can check.
- **A yardstick.** Because it's so simple, k-NN is the baseline other methods have to beat. If a fancy model can't beat k-NN, something is wrong.
- **Similarity is useful on its own.** Recommendation systems ("people who liked this also liked…") and photo search ("find pictures that look like this one") are really nearest-neighbor searches.

## The honest caveats

- **Slow to answer.** Training is free, but every question means measuring the distance to *every* stored example. With millions of examples, that's a lot of measuring, so real systems use clever indexes to skip most of them.
- **Units matter.** If petal width were written in millimetres and petal length in centimetres, width would look 10 times more important to the ruler. People usually rescale every measurement to a similar range first.
- **Choosing k is a balancing act.** Too small and one odd example fools you; too large and the vote is swamped by far-away examples, so the biggest group wins.
- **Too many measurements spoil "closeness".** With hundreds of measurements per item, every item ends up roughly the same distance from every other, and "nearest" stops meaning much. This is called the *curse of dimensionality*.
- **Junk measurements hurt.** A measurement that has nothing to do with the species (say, the time of day the flower was picked) still counts in the distance and blurs who the real neighbors are.
