# DBSCAN — Level 3: High-school student

> **Example problems:** Geospatial hotspot clustering (GPS points), Outlier / noise detection, Image segmentation  ·  **Type:** Unsupervised — density-based clustering  ·  **Guarantee:** No objective optimized; core-point clusters are deterministic, border points depend on visit order; O(n log n) typical with a spatial index, O(n²) worst case
> **Used for:** Finding arbitrarily shaped clusters and labeling sparse points as noise, without choosing the number of clusters
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Fourteen taxi pickups on a small city map. One grid unit is 100 metres, so (2, 1) means 200 m east and 100 m north of the map's corner.

```
  8 | .  .  .  .  .  .  .  .  .  L  .
  7 | .  N  .  .  .  .  .  .  J  K  .
  6 | .  .  .  .  .  .  .  H  I  .  .
  5 | .  .  .  .  .  .  F  G  .  .  .
  4 | .  .  .  .  .  .  .  .  .  .  .
    | .  .  .  .  .  M  .  .  .  .  .
  3 | .  .  .  .  .  .  .  .  .  .  .
  2 | .  C  D  E  .  .  .  .  .  .  .
  1 | .  A  B  .  .  .  .  .  .  .  .
    +-------------------------------
      0  1  2  3  4  5  6  7  8  9  10
```

| Pickup | A | B | C | D | E | F | G | H | I | J | K | L | M | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (x, y) | (1,1) | (2,1) | (1,2) | (2,2) | (3,2) | (6,5) | (7,5) | (7,6) | (8,6) | (8,7) | (9,7) | (9,8) | (5,3.5) | (1,7) |

By eye: a compact market square at bottom left (A–E), a long diagonal riverside promenade (F–L), and two stray pickups (M, N). Let's see whether DBSCAN agrees.

**Settings:** radius **eps = 1.5** (150 m) and crowd size **minPts = 4**, counting the point itself.

## Step 1 — Distances that matter

Straight-line distance is √((x₁ − x₂)² + (y₁ − y₂)²), and "within eps" means a distance of **at most** eps. On this grid, three distances come up again and again:

- side by side (e.g. A to B): √1 = **1.00**, within 1.5;
- diagonal (e.g. A to D): √2 = **1.41**, within 1.5;
- two steps (e.g. C to E): √4 = **2.00**, too far.

## Step 2 — Count neighbours and hand out badges

For each pickup, list the others within 1.5, then add 1 for the pickup itself.

| Pickup | Neighbours within 1.5 | Count (incl. itself) | Core? (count ≥ 4) |
|---|---|---|---|
| A | B, C, D | 4 | **core** |
| B | A, C, D, E | 5 | **core** |
| C | A, B, D | 4 | **core** |
| D | A, B, C, E | 5 | **core** |
| E | B, D | 3 | no |
| F | G, H | 3 | no |
| G | F, H, I | 4 | **core** |
| H | F, G, I, J | 5 | **core** |
| I | G, H, J, K | 5 | **core** |
| J | H, I, K, L | 5 | **core** |
| K | I, J, L | 4 | **core** |
| L | J, K | 3 | no |
| M | none (nearest is F at 1.80) | 1 | no |
| N | none (nearest is C at 5.00) | 1 | no |

The non-core pickups split into two kinds. E, F and L each sit within 1.5 of a core pickup, so they are **border** points. M and N have no core pickup within reach, so they are **noise**.

## Step 3 — Grow the clusters

Visit the pickups in alphabetical order:

1. **A** is core and unclaimed → start **cluster 1**. Add A's neighbours B, C, D.
2. **B** is core → spread: add its new neighbour E.
3. **C** and **D** are core, but all their neighbours are already in cluster 1.
4. **E** is not core → it joins as a border point, but we **don't spread from it**. Cluster 1 is finished: **{A, B, C, D, E}**.
5. **F** is unclaimed but not core → label it **noise for now**.
6. **G** is core and unclaimed → start **cluster 2**. Add F (it switches from noise to border), H and I.
7. Spread through the cores: H adds J, I adds K, J adds L. K and L add nothing new, and L is not core, so the spreading stops.
8. Cluster 2 is finished: **{F, G, H, I, J, K, L}**.
9. **M** and **N** are not core and nobody reached them → **noise**.

**Result:** 2 clusters and 2 noise points, exactly what we saw by eye. Notice that nobody told DBSCAN "find 2 clusters", and that cluster 2 is a long diagonal strip, not a round blob.

## Step 4 — Choosing eps with the "k-distance" list

A pickup is core exactly when its **3rd-nearest other pickup** (minPts − 1 = 3) is within eps. So list that distance for every pickup and sort it:

| 3rd-nearest distance | 1.00 | 1.41 (×8) | 1.80 | 2.00 | 2.24 | 2.50 | 5.32 |
|---|---|---|---|---|---|---|---|
| Pickups | D | A, B, C, G, H, I, J, K | F | E | L | M | N |

There's a jump after 1.41: the "inside a crowd" pickups all sit at 1.00–1.41, and then the values start climbing. Putting eps just above the jump, anywhere from 1.42 to 1.80, makes exactly those nine pickups core. Our 1.5 sits in that range. On a real map you plot this sorted list and look for the bend (the "knee").

## Step 5 — What happens with other settings

| eps | Clusters found | Noise |
|---|---|---|
| 1.0 | 1: {B, C, D, E} | A, F, G, H, I, J, K, L, M, N |
| 1.4 | same as 1.0 | same as 1.0 |
| **1.5** | **2: {A–E} and {F–L}** | **M, N** |
| 2.0 | 2: {A–E} and {F–L plus M} | N |
| 2.5 | 1: everything except N | N |

- **Too small (1.0–1.4):** the diagonal neighbours (1.41 apart) no longer count, so only D still has enough neighbours to be core. A, the corner of the market square, becomes noise, and the whole promenade vanishes.
- **A bit bigger (2.0):** F now reaches M (1.80 away) and becomes core, so M joins the promenade as a border point.
- **Too big (2.5):** M is exactly 2.50 from both E and G, so it becomes core and acts as a **bridge**. The market square and the promenade merge into one cluster through a single stray pickup.

Changing minPts with eps = 1.5: with minPts = 3 or 5 you get the same two clusters (only the core/border badges change), and with minPts = 6 nobody is core, so everything is noise.

## Why it works

- **Density is just a count.** "At least 4 pickups within 150 m" works the same whether the crowd is round, square or a diagonal strip. The cluster's shape comes from the chain of core points, not from a centre.
- **Clusters are chains of crowded spots.** Two core points within eps of each other always end up in the same cluster, so a cluster can bend and stretch as far as the crowd does.
- **Gaps stop the spreading.** The market square and the promenade are separated by a stretch with no core points, so no chain crosses it.
- **Noise is allowed.** Unlike k-means, DBSCAN never forces M or N into a group. A lone pickup is reported as just that.

## Where it can go wrong

- **eps is a real choice.** Step 5 shows the answer jumping from 1 cluster to 2 and back to 1 as eps moves between 1.0 and 2.5.
- **Bridges.** A few points in a gap (like M at eps = 2.5) can glue two separate hotspots together. This is called **chaining**.
- **Different densities.** If downtown pickups were 50 m apart and suburban ones 300 m apart, no single eps would suit both: one would merge downtown into a blob, the other would call the suburbs noise.
- **Ties on the border.** A border point within eps of core points from two clusters joins whichever cluster reaches it first, so the visit order matters (only for border points, never for core points).
- **Real GPS.** Latitude and longitude are angles, not metres. At latitude 60°, one degree of longitude covers only half the ground distance of one degree of latitude (cos 60° = 0.5). Measure great-circle distance, or convert to metres first.
