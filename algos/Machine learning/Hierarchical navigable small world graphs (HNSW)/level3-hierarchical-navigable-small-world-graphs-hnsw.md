# Hierarchical navigable small world graphs (HNSW) — Level 3: High-school student

> **Example problems:** Semantic search over text embeddings, Image similarity search, Retrieval for retrieval-augmented generation (RAG)  ·  **Type:** Unsupervised — approximate nearest-neighbor search (graph index)  ·  **Guarantee:** No formal recall guarantee (approximate); search cost grows roughly logarithmically with n in practice (Malkov & Yashunin); O(n·M) memory for M links per node
> **Used for:** Fast approximate nearest-neighbor search over millions of embedding vectors
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Twelve article titles, each already turned into an **embedding** by a language model. Real embeddings have hundreds of numbers; these are squashed to **2 numbers** so we can draw them and do the arithmetic by hand. Titles about the same topic sit close together: cooking top-left, pets top-right, sport bottom-right, space bottom-left.

| Id | Title | Embedding (x, y) |
|---|---|---|
| A | Easy pasta recipe | (1, 8) |
| B | Baking bread at home | (2, 9) |
| C | Best pizza dough | (3, 8) |
| D | Training a puppy | (8, 9) |
| E | Why cats purr | (9, 8) |
| F | Feeding a goldfish | (7, 7) |
| G | Tennis serve tips | (8, 2) |
| H | World Cup final | (9, 3) |
| I | Marathon training plan | (6, 3) |
| J | Mars rover photos | (2, 2) |
| K | How rockets launch | (3, 1) |
| L | Life on Europa | (1, 3) |

**Closeness** is ordinary straight-line distance: from (x₁, y₁) to (x₂, y₂) it's √((x₁ − x₂)² + (y₁ − y₂)²). Smaller distance = more similar meaning.

**Goal:** given a new question, find the closest title while measuring **fewer than all 12** distances. With 12 titles that saves little, but the same steps on a million titles save almost everything (Step 7).

## Step 1 — Decide each title's floors with coin flips

Every title lives on **floor 0**. For each title, flip a coin: heads, it also goes up to floor 1 and you flip again; tails, stop. On average half the titles reach floor 1, a quarter reach floor 2, and so on. Our flips came out as:

- **Floor 2:** H
- **Floor 1:** H, A, D, J
- **Floor 0:** all twelve

(The average would be 6 titles on floor 1 and 3 on floor 2; we got 4 and 1. That's just luck, and it's fine.)

## Step 2 — Build the index, one title at a time

Insert the titles in the order **H, A, J, D, G, B, L, E, K, C, F, I**. For each new title, on every floor it lives on:

1. **Search** the index built so far (using the search of Steps 4–5) for the 3 closest titles already there.
2. **Link** the new title to the **2** closest of those, with two-way links.
3. **Cap the links.** On floor 0 a title may keep at most **4** links; on higher floors, at most **2**. If an old title goes over the cap, it drops its **farthest** link.

**One insertion in detail: C, "Best pizza dough" at (3, 8).** C lives only on floor 0.

- Floor 2 holds only H: distance from C to H = **7.81**.
- Floor 1, starting at H: H's links are D (**5.10**) and J (**6.08**). Move to D. D's links are A (**2.00**) and H (already seen). Move to A. A's links (D, J) are both seen, so stop at **A**.
- Floor 0, starting at A, keeping the best 3 found: the 3 closest turn out to be B (**1.41**), A (**2.00**) and D (**5.10**).
- Link C to the 2 closest, **B and A**. A now has 5 links (B, L, J, D, C), one over the cap, so A drops its farthest link, **D** (A to D = 7.07).

## Step 3 — The finished index

**Floor 2:** H alone. It is the **entry point** where every search starts.

**Floor 1** (the "express" floor): A — D — H — J — A, a ring of 4.

**Floor 0** (everyone):

| Title | Links on floor 0 |
|---|---|
| A | B, C, J, L |
| B | A, C, D |
| C | A, B |
| D | B, E, F, H |
| E | D, F, H |
| F | D, E |
| G | H, I, J |
| H | D, E, G, I |
| I | G, H |
| J | A, G, K, L |
| K | J, L |
| L | A, J, K |

Each topic's titles link to each other, and a few links (B–D, D–H, J–G, A–J) bridge topics. Those bridges are what let a search cross the map.

## Step 4 — Search: "How do I bake sourdough?"

The question's embedding is **q = (2.4, 8.7)**. Distances from q (we'll only compute the ones the search needs):

1. **Floor 2.** Start at H: distance **8.72**. H has no links on this floor, so drop to floor 1 at H.
2. **Floor 1.** H's links: D (**5.61**), J (**6.71**). D is closer than H, so move to D. D's links: A (**1.57**), H (seen). Move to A. A's links D and J are already measured and farther. Stop at **A**; drop to floor 0.
3. **Floor 0.** A's links: B (**0.50**), C (**0.92**), L (**5.87**), J (6.71, already known). Move to B. B's links: A and C (seen), D (5.61, known). Nothing beats B. **Answer: B, "Baking bread at home"**, at distance 0.50.

**Check by brute force:** the closest title really is B (0.50), then C (0.92), then A (1.57). The search measured **7 of the 12** titles (H, D, J, A, B, C, L) and never touched pets, sport or most of space.

## Step 5 — Search: "Puppy treat recipe", and how greedy gets stuck

This question sits between cooking and pets: **q = (5, 9)**. Brute force says the true closest is **C, "Best pizza dough", at 2.24**; then F at 2.83, then B and D tied at 3.00.

**Floors 2 and 1:** start at H (**7.21**). H's links: D (**3.00**), J (**7.62**). Move to D. D's links: A (**4.12**), H (seen). A is farther than D, so stop at **D**.

**Floor 0, version 1: keep only the single best (list size 1).**

1. At D (3.00). D's links: B (**3.00**), E (**4.12**), F (**2.83**), H (7.21). F is the best, so move to F.
2. At F (2.83). F's links are D and E, both already measured and farther. **Stop. Answer: F, "Feeding a goldfish".** Wrong!

The search got stuck. C is closer, but the only way to reach it is **through B**, and B (3.00) looked worse than F (2.83), so it was never explored. This is a **local minimum**: no neighbor is better, yet you're not at the best spot.

**Floor 0, version 2: keep the best 3 seen so far (list size 3).**

1. At D. Measure B (3.00), E (4.12), F (2.83), H (7.21). The list of the best 3 is now **{F 2.83, D 3.00, B 3.00}**.
2. Explore F: its links D and E are already measured. Nothing new.
3. Explore B, which stayed on the list even though it isn't the best: B's links are A (**4.12**, not good enough for the list) and **C (2.24)**, the best yet. List: **{C 2.24, F 2.83, D 3.00}**.
4. Explore C: its links A and B are already measured. Every title on the list has been explored, so **stop. Answer: C**, correct.

The longer list cost **one more** distance (8 titles measured instead of 7) and fixed the mistake. In real HNSW this list size is called **ef** ("exploration factor"), and you choose it at search time.

## Step 6 — What the floors are for

The floors give **long jumps first** and **short, precise steps last**. On floor 1, the hop H → D crosses half the map, and the hop D → A crosses from pets to cooking. Floor 0 then only has to polish the answer locally.

To be honest about this tiny example: floor 0 here happens to contain the same shortcut (H links straight to D), so a search that skipped the upper floors and started at H would do about as well. The floors pay off when the collection is big and floor 0 is a dense tangle of short links, where crossing the map one short hop at a time takes many steps. Step 7 measures how much.

## Step 7 — Does it scale?

Twelve titles is too few to show real savings, so here is a run of the same algorithm, written in plain Python, on **20,000 random points with 32 numbers each** (in 100 overlapping clusters, a rough stand-in for embeddings). Each point kept up to 8 links (16 on floor 0), chosen with the smarter "different directions" rule from Level 4, and 200 test questions were checked against brute force:

| List size (ef) | True closest found | Distances measured per question (of 20,000) |
|---|---|---|
| 1 | 35.5% of questions | 80 (0.4%) |
| 10 | 90.0% | 173 (0.9%) |
| 20 | 98.5% | 222 (1.1%) |
| 50 | 100% | 296 (1.5%) |

At ef = 20 the search found the true closest point for 197 of the 200 questions while measuring about **1 point in 90**. The coin flips produced floors of 20,000, 2,483, 314, 40, 10, 2 and 1 points. The lower floors each hold about 1/8 of the floor below, because with 8 links per point the "coin" lands heads 1 time in 8; the top few floors are too small to follow the pattern closely.

**Same graph, floor 0 only** (each question starts at a random point on floor 0 instead of coming down from the top):

| ef | With floors: found / measured | Floor 0 only: found / measured |
|---|---|---|
| 1 | 35.5% / 80 | 13.5% / 51 |
| 20 | 98.5% / 222 | 96.0% / 232 |

The floors matter most for a pure greedy walk (ef = 1), which they make about 2.6 times as reliable. With a decent candidate list the gain shrinks to a few percent here, probably because with 32 numbers per point floor 0 already contains plenty of useful shortcuts. Researchers have reported the same pattern on real high-dimensional embeddings (Level 6).

## Why it works

- **Close things link to close things.** Because each title links to its nearest neighbors, moving to a closer neighbor almost always moves you toward the answer, like walking downhill.
- **Upper floors are a fast lane.** A higher floor has few titles spread far apart, so its links are long. A handful of hops there covers distances that would take dozens of hops on floor 0. It's the same idea as a *skip list*, a way of searching sorted lists with express lanes.
- **A longer candidate list escapes dead ends.** Keeping several candidates means a slightly-worse title (like B) still gets explored, and its neighbors may hold the answer.
- **The search builds the index.** Inserting a title uses the same search to find its neighbors, so the index is built in roughly (number of titles) × (cost of one search).

## Where it can go wrong

- **Approximate, not exact.** As Step 5 showed, a small list can return a wrong answer with no warning. Bigger ef means better accuracy and slower search.
- **Bad bridges.** If no link connects two regions, a search that starts on the wrong side can't cross. That's why real HNSW links more neighbors (often 16 to 64) and uses a smarter rule for *which* neighbors to keep, preferring links that point in **different directions** rather than to several titles in one clump (Level 4).
- **Too few links.** We used 2 links per title to keep the tables small. Real libraries use more; the price is memory.
- **Deletions.** Removing a bridge title such as D (the floor-0 link from cooking to pets) forces searches onto longer detours, and in a sparser graph it could cut a region off entirely. Libraries usually just mark items as deleted and skip them in results.
- **Garbage in.** HNSW only finds what's close in the embedding. If the language model maps "puppy treat recipe" next to fish food, HNSW will return fish food very efficiently.

*Note:* real systems often measure closeness by the angle between embeddings (cosine similarity) instead of straight-line distance. When all embeddings have the same length, both give the same ranking.
