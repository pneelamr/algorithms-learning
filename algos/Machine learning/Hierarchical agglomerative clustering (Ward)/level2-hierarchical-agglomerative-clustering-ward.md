# Hierarchical agglomerative clustering (Ward) — Level 2: ELI10

> **Example problems:** Gene-expression / phylogenetic trees, Customer segmentation, Document taxonomy  ·  **Type:** Unsupervised — clustering (hierarchical)  ·  **Guarantee:** Deterministic greedy merges, each the smallest possible increase in within-cluster variance; hierarchy is not globally optimal; O(n²) memory, O(n² log n)+ time
> **Used for:** Building a tree (dendrogram) of nested clusters without choosing the number of clusters up front
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A biologist measures how active thousands of genes are in a cell under different conditions: heat, cold, drought, and so on. Genes that rise and fall *together* are probably working on the same job. The question: **which genes behave alike, and how do those groups nest inside bigger groups?**

Nobody tells you in advance how many groups there should be. Maybe there are 3 big families of genes, each splitting into smaller sub-families. Hierarchical clustering answers all of these at once, by building a **tree of groups** called a **dendrogram**.

## The analogy, expanded

Back to the playground, but now with a rule for *which* join happens next.

- **Spread** is how far kids in a group stand from their group's middle point, added up (squared, to be precise, so far-away kids count extra).
- **Start:** every kid is a group of one. Nobody is spread out, so the total spread is zero.
- **Each round:** look at every possible pair of groups and ask, "If these two joined, how much would the total spread go up?" Do the join that adds the **least** extra spread.
- **Repeat** until there's one group.

That rule is **Ward's method**. It has a sneaky side effect: joining two *big* groups usually adds a lot of spread, because many kids suddenly have a far-away middle point. So Ward's method tends to let small groups and lone kids join up first, and big groups merge late. The teams it makes come out tight and fairly even in size.

**Agglomerative** means "gathering together": start with tiny groups and glue them. (The opposite, *divisive* clustering, starts with everyone in one group and splits.)

## The plain walk-through

1. **Measure.** Each gene becomes a list of numbers, one per condition.
2. **Start small.** Every gene is its own cluster.
3. **Score every possible merge** by how much it would increase the total spread.
4. **Merge the cheapest pair** and write down the merge and its cost.
5. **Repeat** steps 3–4 until everything is one cluster. With n genes, that's exactly n − 1 merges.
6. **Draw the tree.** Each merge is a joint in the tree, drawn at a height equal to its cost. Cheap early merges sit near the bottom; expensive late merges sit near the top.
7. **Cut the tree** with a horizontal line. Every branch hanging below the line is one cluster. Cut where there's a big jump in height: that's where the method was forced to glue together groups that really don't belong together.

## Why it matters

- **You don't pick the number of groups first.** Methods like k-means make you choose "k = 3" before you start. Here you build the tree once and then look at it to decide.
- **You see the nesting.** Genes form families inside families; customers form segments inside segments; documents form topics inside subjects. A tree shows all those levels at once.
- **The tree is a picture.** The heatmaps with a tree drawn along the side that you see in biology papers come from exactly this method (Ward is one of several linking rules people use).
- **It's deterministic.** The same data give the same tree every time, with no random starting points (unlike k-means).
- **Tight, balanced groups.** Ward's rule gives compact, roughly round clusters of similar size, which is usually what people want when they say "groups".

## The honest caveats

- **No take-backs.** Once two genes are merged they stay together forever, even if later it turns out they'd fit better in different groups. The tree is built greedily, one cheapest step at a time, so it isn't guaranteed to be the best possible grouping.
- **It gets slow and memory-hungry.** It keeps the distance between every pair of items, so 20,000 genes means about 200 million pairs. Fine for thousands of items; painful for millions.
- **It likes round blobs.** Long, snaky or ring-shaped groups get chopped into pieces. Density-based methods such as DBSCAN handle those shapes.
- **Units matter.** If one measurement has much bigger numbers than the others, it dominates the distances. Scientists usually rescale each measurement first.
- **Where to cut is a judgment call.** The tree doesn't tell you the "right" number of clusters; you still have to decide.
