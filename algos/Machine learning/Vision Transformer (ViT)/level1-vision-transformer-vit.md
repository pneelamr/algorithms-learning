# Vision Transformer (ViT) — Level 1: ELI5

> **Example problems:** Image classification (ImageNet), Medical image classification, Backbone for detection and segmentation  ·  **Type:** Supervised — image classification (transformer architecture)  ·  **Guarantee:** No global-optimum guarantee; attention costs O(N²·d) for N = HW/P² patches; weaker built-in assumptions than CNNs, so it needs large-scale pretraining to match them (Dosovitskiy et al. 2021)
> **Used for:** Applying a standard transformer to images by treating fixed-size patches as tokens
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine cutting a photo into lots of little square stickers, like a puzzle, and writing on the back of each sticker where it came from. Now every sticker gets to look at every other sticker and ask, "what do you show?" A furry ear sticker finds a whiskers sticker and a paw sticker, and together they agree: "this is a cat!"

A Vision Transformer is a computer that **looks at pictures that way**: it chops the picture into squares, lets all the squares talk to each other at once, and then they vote on what the picture shows.

It learns by looking at millions and millions of pictures, and the more pictures it sees, the better it gets at telling a dog from a dolphin.
