# Hierarchical navigable small world graphs (HNSW) — Level 2: ELI10

> **Example problems:** Semantic search over text embeddings, Image similarity search, Retrieval for retrieval-augmented generation (RAG)  ·  **Type:** Unsupervised — approximate nearest-neighbor search (graph index)  ·  **Guarantee:** No formal recall guarantee (approximate); search cost grows roughly logarithmically with n in practice (Malkov & Yashunin); O(n·M) memory for M links per node
> **Used for:** Fast approximate nearest-neighbor search over millions of embedding vectors
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A help website has **a million** short articles. You type "my laptop won't turn on". The article you want might be titled "Device fails to power up". It doesn't share a single word with what you typed, but it **means** the same thing.

Modern search handles this in two parts:

1. **A "meaning map."** A language model turns every piece of text into a list of numbers, called an **embedding**: a position on a giant map where texts that mean similar things sit close together. "Won't turn on" and "fails to power up" land near each other. Real maps have hundreds of directions instead of 2, but the idea is the same.
2. **A "nearest point" search.** Your question also becomes a point on the map. The answer is the article **closest** to it.

Part 2 is the problem. The obvious way is to measure the distance from your question to **all one million** articles and pick the smallest. That's a million measurements for every single question, and a busy website gets thousands of questions per second. **HNSW finds the closest articles while measuring only a few hundred or a few thousand of them**, and it's right almost every time.

## The analogy, expanded

Think about travelling to a friend's house in a city you've never visited, with no map. You only know who is near whom.

- **On foot (the bottom floor).** Every house knows its handful of nearest neighbors. You stand at some house, look at its neighbors, and walk to whichever one is closest to your friend's address. Repeat. This works, but if you start on the far side of the country, it takes forever: you can only take little steps.
- **By bus (the middle floor).** Only some houses have a bus stop, and each stop connects to a few other stops that are farther apart. You ride buses to get to the right neighborhood quickly.
- **By plane (the top floor).** Very few houses have an airport, and airports connect over huge distances.

So you fly to the right region, take buses to the right neighborhood, and walk the last few houses. HNSW stacks the articles into exactly these **floors**: every article lives on the bottom floor, about one in 16 also on the floor above, about one in 256 on the floor above that, and so on. (The ratio 16 matches a common setting of 16 links per article; it's a dial.)

How does an article end up on a higher floor? **Pure luck**, like rolling a die. That sounds careless, but it spreads the "airports" evenly across the map without anyone planning them.

## The plain walk-through

**Building the index (done once, ahead of time):**

1. Take the articles one at a time.
2. Roll the die to decide how many floors up this article goes.
3. Search the index built so far to find the article's closest neighbors on each of its floors (using the search below).
4. Connect the new article to a small number of those neighbors, say 16, with two-way links. If an old article now has too many links, it drops its farthest ones.

**Answering a question:**

1. Start at the one article on the very top floor (the entry point).
2. **Hop greedily:** look at the current article's linked neighbors on this floor; move to whichever is closer to your question. Keep going until none of them is closer.
3. **Drop down a floor** and repeat from where you landed. Each floor has more articles and shorter links, so the steps get finer.
4. On the bottom floor, keep a short **list of the best candidates so far** (say the best 50) instead of just one, and keep exploring their neighbors until nobody new gets onto the list.
5. Return the closest few articles from that list.

Step 4 matters. If you only ever follow the single closest article, you can get **stuck** at a spot where every neighbor is farther away even though a better article exists two hops away. Keeping a list of 50 candidates means you explore several paths at once and rarely get trapped. A longer list is slower but more accurate, and you can choose that trade-off for each search.

## Why it matters

- **Chatbots that look things up.** Before a chatbot answers a question about your company's documents, it searches for the most relevant passages and reads them first. That's called *retrieval-augmented generation* (RAG), and the "search" step is usually an HNSW index or something like it.
- **Photo search.** "Find photos that look like this one" works the same way: turn every image into an embedding, then find the nearest ones.
- **Recommendations.** "Songs like this one" or "products like this one" are nearest-neighbor questions too.
- **It's fast in practice.** Measuring a million distances one by one takes noticeable time on every question. HNSW typically answers in a small fraction of that, and the gap grows as the collection grows.
- **You can add new items any time.** New articles get inserted the same way as the old ones, without rebuilding everything.

## The honest caveats

- **"Almost always" is not "always."** HNSW is *approximate*. It might return the second-best article instead of the best one. In practice it's tuned to find the true nearest item 90–99% of the time.
- **It eats memory.** Every article stores its own list of links, and the whole thing usually has to sit in the computer's fast memory (RAM).
- **Deleting is awkward.** Removing an article can leave holes in the web of links, so most libraries just mark it "deleted" and skip it in the results.
- **It's only as good as the meaning map.** If the language model puts two unrelated texts close together, HNSW will faithfully find the wrong one quickly.
- **It needs tuning.** The number of links per article and the length of the candidate list trade speed, memory and accuracy against each other.
