# Principal component analysis (PCA) — Level 2: ELI10

> **Example problems:** Visualizing the Iris dataset in 2D, Eigenfaces (face recognition), Gene-expression visualization  ·  **Type:** Unsupervised — dimensionality reduction  ·  **Guarantee:** Exact: top-k covariance eigenvectors give the minimum-squared-error rank-k linear projection (Eckart–Young); O(nd² + d³)
> **Used for:** Compressing many correlated features into a few uncorrelated directions for visualization, denoising, and preprocessing
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A botanist measured **4 things** about **150 iris flowers**: petal length, petal width, sepal length and sepal width (sepals are the leaf-like parts under the petals). The flowers come from 3 species, and you want to *see* whether each species forms its own group.

But a page only has 2 directions: left–right and up–down. Four measurements don't fit. You could pick 2 of the 4 and ignore the others, but then you throw information away. **PCA does better: it builds 2 brand-new numbers, each a mixture of all 4 measurements, chosen to keep as much of the difference between flowers as possible.**

## The analogy, expanded

Back to the flashlight. Picture every flower as a dot floating in space, so the whole dataset is a **cloud of dots**. A shadow of that cloud on the wall is a flat picture of it.

- From a bad angle, the shadow piles the dots on top of each other and you learn nothing.
- From a good angle, the dots spread out wide and groups become visible.

PCA finds the good angle step by step:

- **First direction:** the way the cloud is *longest*, like the long side of a cigar. This is the **first principal component**.
- **Second direction:** at a right angle to the first, the way the cloud is *next-longest*. This is the **second principal component**.
- And so on, each new direction at a right angle to all the earlier ones.

The shadow on the first two directions is the best flat picture you can make of the cloud.

## The plain walk-through

1. **Make a table:** one row per flower, one column per measurement.
2. **Find the middle:** average each column, then shift every flower so the "average flower" sits at zero. We care about how flowers *differ*, not where the group sits.
3. **Find the longest direction:** the line through the middle along which the dots are most spread out.
4. **Find the next direction:** the line at a right angle to the first that has the most spread left over. Repeat if you want more.
5. **Keep only a few:** stop once the directions you've kept cover most of the spread, say 95%.
6. **Re-describe each flower** by how far along each kept direction it sits. Those are its new numbers, and those are what you plot.

For the iris flowers, the first direction alone holds about **92%** of all the spread, and the first two hold about **98%**. Plot those two numbers and the species show up as clusters: setosa sits completely apart, and the other two sit side by side with a little overlap.

## Why it matters

- **See data you couldn't draw.** Whether each item has 4 measurements or 20,000 (as with gene activity), PCA squeezes it into a 2D picture you can look at.
- **Shrink data.** A face photo has thousands of pixels, but faces vary in a limited number of ways. PCA's "eigenfaces" describe a face with a few dozen numbers, enough to recognize it.
- **Clean up noise.** The tiny leftover directions are often mostly measurement noise. Dropping them smooths the data.
- **Speed up other methods.** Fewer numbers per item means faster clustering and classification afterwards.
- **Spot measurements that move together.** Petal length and petal width rise together; PCA notices they're mostly one "petal size" signal.

## The honest caveats

- **Straight lines only.** If the cloud curves, like a banana or a rolled-up sheet, a flat shadow mashes parts of it together. Later algorithms such as t-SNE handle curves.
- **Most spread isn't always what you care about.** The direction where flowers vary most might not be the one that separates the species.
- **Units matter.** Record one measurement in millimetres instead of centimetres and its numbers look 10 times more spread out, so PCA chases it. People usually rescale every column first.
- **The new numbers are blends** ("0.86 × petal length + 0.36 × petal width + …"), which are harder to put a name to than the original measurements.
