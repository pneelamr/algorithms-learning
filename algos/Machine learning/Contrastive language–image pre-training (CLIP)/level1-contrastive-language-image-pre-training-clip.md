# Contrastive language–image pre-training (CLIP) — Level 1: ELI5

> **Example problems:** Zero-shot image classification, Text-to-image search, Guiding and filtering image generators  ·  **Type:** Self-supervised — contrastive representation learning (image–text)  ·  **Guarantee:** No global-optimum guarantee; the symmetric InfoNCE loss over a batch of N pairs costs O(N²·d), and log N minus the loss lower-bounds the image–text mutual information (van den Oord et al. 2018)
> **Used for:** Learning a shared embedding space for images and text from captioned images, enabling zero-shot classification and search
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a giant matching game. You have a pile of photos and a pile of little name cards, and your job is to put each card next to the photo it belongs to. "A dog catching a ball" goes with the dog picture, not the cat picture. Play this game millions of times and you get really good at knowing which words go with which pictures.

CLIP is a computer that **learned by playing that matching game** with hundreds of millions of pictures and captions from the internet.

Now you can show it a picture it has never seen and some cards it has never seen, like "a zebra" and "a fire truck", and it can still pick the card that fits best, even though nobody ever taught it the word "zebra" with a lesson of its own.
