# UMAP — Level 2: ELI10

> **Example problems:** Visualizing handwritten digits (MNIST), Single-cell RNA-seq maps, Exploring clusters of text embeddings  ·  **Type:** Unsupervised — visualization & dimensionality reduction (manifold learning)  ·  **Guarantee:** No global-optimum guarantee (non-convex, stochastic layout); built on an approximate k-NN graph, so it scales to millions of points; keeps more global structure than t-SNE in practice, not provably
> **Used for:** Fast 2-D/3-D maps of high-dimensional data that keep local neighborhoods, and general nonlinear dimensionality reduction
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

The MNIST collection has **70,000 pictures of handwritten digits**, each 28 × 28 = 784 pixels. To a computer, each picture is a list of 784 numbers. You'd like one picture on a page that shows how all 70,000 relate: do the 4s and 9s get mixed up? Are there two different ways people write 7?

You can't draw 784 directions. **UMAP** ("Uniform Manifold Approximation and Projection", McInnes, Healy and Melville, 2018) gives every picture a dot on a flat page, so that pictures which look alike get dots close together.

## The analogy, expanded

Back to the playground.

**1. Everyone lists their closest friends.** Each picture finds the 15 pictures that look most like it (counting how different the pixels are). Those are its **neighbors**. Most of a 3's neighbors are other 3s, with maybe a few 8s.

**2. Everyone uses their own ruler.** In a crowded part of the school, your nearest friend sits right next to you. In a quiet corner, your nearest friend might be across the room. UMAP says "your nearest friend is always your closest friend", whether that's 1 seat or 10 seats away, and judges your other friends **relative to that**. So pictures in sparse regions (unusual handwriting) still get proper friendships, instead of being treated as loners.

**3. Friendships get strengths.** Your nearest friend gets strength 1. Friends a bit farther away get weaker strengths, like 0.6 or 0.3. If two kids list each other, the rope between them is stronger. If only one lists the other, it's still a rope, just weaker.

**4. Ropes and pushes.** Now put everyone on the page at some starting spot and let the ropes work:
- every rope **pulls** its two friends together (stronger ropes get pulled more often);
- every so often, a kid is **pushed away** from a few randomly chosen kids, who are almost always not friends.

The pulls make groups; the pushes keep groups from collapsing into one blob and spread them apart.

**5. Settle down.** Repeat this hundreds of times, making each nudge a little smaller than the last, until the picture stops changing much.

## The plain walk-through

1. **Measure:** for each picture, find its 15 nearest pictures. UMAP uses a fast "good enough" neighbor search, so it doesn't compare every pair.
2. **Weigh:** turn each neighbor's distance into a friendship strength between 0 and 1, using that picture's own ruler.
3. **Combine:** merge "A lists B" and "B lists A" into one rope strength.
4. **Start:** place the dots using a quick first guess based on the rope network itself.
5. **Pull and push:** for many rounds, pull roped pairs together and push random pairs apart.
6. **Read the map:** you'll see about 10 islands, one per digit. 4, 7 and 9 sit near each other, and 3, 5 and 8 sit near each other, because those digits really are written in similar ways.

## Why it matters

- **Speed.** UMAP maps all 70,000 MNIST digits in about a minute or two on a laptop (exact time depends on the machine) and scales to millions of points. Its older cousin t-SNE (earlier in this list) used to be far slower at that size.
- **Biology runs on it.** In single-cell RNA sequencing, each cell is described by thousands of gene measurements. UMAP maps of cells, where each island is a cell type, appear in a large share of single-cell papers.
- **Exploring AI embeddings.** Language models turn sentences into long lists of numbers. UMAP lets you see which documents cluster together.
- **More than pictures.** It can squeeze data into 10 or 20 dimensions (not just 2) as a preparation step for clustering, and it can place **new** points onto an existing map.

## The honest caveats

- **Distances between islands don't mean much.** Two islands far apart on the page are not necessarily very different, and island sizes don't reflect how many points or how spread out they are.
- **Settings change the picture.** Fewer neighbors make many small islands; more neighbors show broader structure. Different random starts give slightly different maps.
- **It can invent or hide groups.** A smooth, continuous dataset can come out looking like separate clusters. Always check clusters with something other than the picture.
- **No meaning for the axes.** Unlike PCA's directions, "left" and "up" on a UMAP map mean nothing by themselves.
