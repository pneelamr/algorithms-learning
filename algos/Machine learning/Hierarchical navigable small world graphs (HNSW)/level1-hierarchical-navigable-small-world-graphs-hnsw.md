# Hierarchical navigable small world graphs (HNSW) — Level 1: ELI5

> **Example problems:** Semantic search over text embeddings, Image similarity search, Retrieval for retrieval-augmented generation (RAG)  ·  **Type:** Unsupervised — approximate nearest-neighbor search (graph index)  ·  **Guarantee:** No formal recall guarantee (approximate); search cost grows roughly logarithmically with n in practice (Malkov & Yashunin); O(n·M) memory for M links per node
> **Used for:** Fast approximate nearest-neighbor search over millions of embedding vectors
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine you want to visit your grandma, who lives far away. You don't walk the whole way. First you fly to the right city, then you ride a bus to the right street, and then you walk to her door. Big jumps first, then little steps.

HNSW finds things the same way. A computer has a giant pile of notes, and you ask it a question. It makes a few **big jumps** to get near the notes about your topic, then **smaller hops** from note to note, always moving to a note that's more like your question, until it can't find a closer one.

That way it finds a note that matches your question without reading every single note in the pile.
