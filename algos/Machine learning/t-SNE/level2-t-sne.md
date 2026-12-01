# t-SNE — Level 2: ELI10

> **Example problems:** Visualizing MNIST digits in 2D, Single-cell RNA-seq visualization, Word-embedding visualization  ·  **Type:** Unsupervised — nonlinear dimensionality reduction (visualization)  ·  **Guarantee:** Non-convex KL objective → local optima, run-to-run variation; preserves local neighborhoods, not global distances or cluster sizes; O(n²), O(n log n) with Barnes–Hut
> **Used for:** Visualizing high-dimensional data in 2D/3D while keeping similar points close together
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

The MNIST collection holds **70,000 pictures of handwritten digits**, 0 to 9. Each picture is a 28 × 28 grid of pixels, so a computer sees it as a list of **784 numbers** (how dark each pixel is). You'd like to *see* whether the 3s look like other 3s, which 4s get confused with 9s, and which pictures are just badly written.

But a page has only 2 directions. PCA, the "best shadow" method, squashes the 784 numbers down to 2 with a straight-on view, and most of the ten digits overlap in one crowded cloud, because the ways handwriting varies are curvy, not straight. **t-SNE gives up on keeping the whole shape and keeps only one thing: who is near whom.** That turns out to be what you need to see the groups.

## The analogy, expanded

Think of planning seats at a giant party where every guest has a list of their closest friends.

- You don't care where the kitchen is or how far the left wall is from the right wall.
- You only care that **everyone sits near their own friends**.
- You start by seating people at random. Then, again and again, you look at each guest: are their friends far away? Move them closer. Are strangers crammed in next to them? Move them apart a little.
- After many rounds, friend groups form tables, and each table sits apart from the others.

Pictures are the guests; "looks alike" is the friendship.

## The plain walk-through

1. **Measure how alike every pair of pictures is.** Count how different their pixels are. Small difference = look-alikes.
2. **Write each picture's friend list.** For every picture, turn the differences into *friendship scores* that add up to 100%: its nearest look-alikes get most of the score, far-away pictures get almost nothing.
3. **Pick a "number of close friends".** A knob called **perplexity** says roughly how many close friends each picture should have, say 30. t-SNE adjusts each picture's list so each one has about that many, whether it lives in a crowded or a lonely part of the data.
4. **Scatter dots on the page** at random, one per picture.
5. **Write the page's friend lists.** Using the dots' positions, compute the same kind of friendship scores, but with one twist (below).
6. **Compare and nudge.** Where the page says "far apart" but the pictures were friends, pull the dots together. Where the page says "close" but the pictures were strangers, push them apart.
7. **Repeat** about a thousand times, until the two sets of friend lists match as well as they can.

**The twist:** on the page, friendship fades *slowly* with distance, much more slowly than in the original data. So being "somewhat far" on the page is cheap, and different groups can spread out with plenty of space between them instead of being squished into the middle. That slow fading is the "t" in t-SNE (it comes from a curve called the Student-t distribution); SNE stands for *stochastic neighbor embedding*, "placing points using neighbor chances".

On MNIST, the result is about ten islands, one per digit. 4s and 9s often sit side by side, and oddly written digits land on the "wrong" island, which is often exactly what you wanted to find.

## Why it matters

- **See groups in data you can't draw.** Biologists measure thousands of genes in each of hundreds of thousands of cells; a t-SNE map shows the cell types as islands.
- **Check what a model learned.** Word embeddings (lists of a few hundred numbers per word) or a neural network's hidden layers can be mapped to 2D. If "Paris", "Rome" and "Berlin" land together, the model has picked up something about cities.
- **Spot mistakes and oddballs.** A mislabeled picture shows up as a dot sitting on the wrong island.
- **Start a conversation.** A t-SNE map is often the first plot people make to explore a new dataset.

## The honest caveats

- **Island sizes and the gaps between islands don't mean much.** t-SNE only tries to keep close friends close. A big island isn't necessarily a big or spread-out group, and two islands far apart aren't necessarily very different.
- **Every run is a little different.** The dots start at random, so the islands can come out rotated, flipped or rearranged.
- **The knob matters.** A small perplexity can break real groups into fragments, or even make clumps appear in pure random noise; a big one blurs small groups together. Try a few values.
- **It only draws pictures.** It doesn't give a rule for placing a *new* picture; you rerun it (or use an extension).
- **It's slow on huge data** unless you use a sped-up version. Those exist and handle millions of points.
