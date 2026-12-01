# DBSCAN — Level 2: ELI10

> **Example problems:** Geospatial hotspot clustering (GPS points), Outlier / noise detection, Image segmentation  ·  **Type:** Unsupervised — density-based clustering  ·  **Guarantee:** No objective optimized; core-point clusters are deterministic, border points depend on visit order; O(n log n) typical with a spatial index, O(n²) worst case
> **Used for:** Finding arbitrarily shaped clusters and labeling sparse points as noise, without choosing the number of clusters
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A taxi company has the GPS location of every pickup from last Friday night, thousands of dots on a city map. It wants to know **where the hotspots are**, so it can park cars nearby before the rush.

Nobody can say in advance how many hotspots there are. Some are compact (a train station), some are long and thin (a strip of restaurants along a river), and plenty of pickups are one-offs in quiet streets that belong to no hotspot at all.

DBSCAN ("Density-Based Spatial Clustering of Applications with Noise") is built for exactly this. **It finds the crowded areas, whatever their shape, and labels the lonely dots as noise.**

## The analogy, expanded

Back to the playground. To decide who belongs to a crowd, DBSCAN needs two rules from you:

- **How close counts as "next to"?** Say, one arm's length. (DBSCAN calls this distance **eps**.)
- **How many people make a crowd?** Say, 4 kids within arm's length, counting yourself. (DBSCAN calls this **minPts**.)

Every kid then gets one of three badges:

- **Core:** has at least 4 kids (including themself) within arm's length. They're in the thick of a crowd.
- **Border:** doesn't have enough kids nearby to be core, but is within arm's length of a core kid. They're on the edge of a crowd.
- **Noise:** neither. They're on their own.

Crowds form by **holding hands**. Two core kids within arm's length of each other are in the same crowd, and that crowd keeps spreading through every core kid reachable by a chain of such hand-holds. That's why a crowd can bend around a corner or stretch along a line: the chain follows wherever the kids are packed.

## The plain walk-through

1. **Pick the two settings:** a radius (eps) and a crowd size (minPts).
2. **Count neighbours:** for every dot, count how many dots lie within the radius, including the dot itself.
3. **Badge the dense ones:** any dot whose count reaches minPts is a **core** dot.
4. **Start a cluster** at any core dot that doesn't have a cluster yet.
5. **Spread it:** add every dot within the radius of that core dot. Whenever one of the added dots is itself core, spread from it too. Keep going until the cluster stops growing.
6. **Repeat** from the next core dot that still has no cluster.
7. **Whatever is left over is noise.** Non-core dots that ended up inside a cluster are its **border** dots.

On the taxi map, with a radius of about a block and a crowd size of a handful of pickups, the train station becomes one cluster, the riverside restaurants become one long cluster, and the scattered one-off pickups become noise.

## Why it matters

- **You don't choose the number of clusters.** k-means and similar methods make you say "find 5 groups" up front. DBSCAN discovers however many dense areas there are.
- **Any shape works.** Rings, curves, long strips along a road: if the dots are packed and connected, they form one cluster.
- **Built-in outlier detection.** "Noise" is an answer, not an error. A credit-card purchase or sensor reading that sits far from every crowd gets flagged automatically.
- **It's fast enough for big maps.** With a spatial index (a data structure that finds nearby points quickly), it handles millions of GPS points.
- **Other uses:** grouping pixels of similar colour and position in an image into regions, or finding unusual network traffic.

## The honest caveats

- **The radius is a real decision.** Too small, and every dot is noise. Too big, and the whole city becomes one cluster, because two hotspots get joined by a few pickups in between. There's a standard way to choose it (Level 3 shows it), but it's still a judgement call.
- **One radius for the whole map.** Downtown is far denser than the suburbs. A radius that finds downtown hotspots may call every suburban hotspot noise. Newer cousins such as OPTICS and HDBSCAN handle mixed densities better.
- **Edge dots can go either way.** A border dot that sits between two clusters joins whichever cluster reaches it first.
- **Distance needs care.** GPS gives latitude and longitude in degrees, and a degree of longitude shrinks as you move away from the equator. You have to measure real distances on the globe, not just subtract the numbers.
- **Many measurements per item make it harder.** In data with dozens of measurements per item, every point starts to look about equally far from every other, so "dense" stops meaning much.
