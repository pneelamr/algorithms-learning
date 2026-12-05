# Low-rank adaptation (LoRA) — Level 1: ELI5

> **Example problems:** Fine-tuning a language model for a new task, Customizing an image generator to a style, Serving many task-specific adapters on one base model  ·  **Type:** Supervised — parameter-efficient fine-tuning  ·  **Guarantee:** No global-optimum guarantee; trains r·(d+k) parameters per adapted d×k weight instead of d·k; no extra inference latency once the update is merged (W + BA)
> **Used for:** Fine-tuning large pretrained models cheaply by learning a small low-rank update to frozen weights
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a giant cookbook that already knows how to cook almost everything. You want it to make your grandma's soup her special way. Rewriting the whole book would take forever, so instead you stick a few small sticky notes on the right pages: "a bit more salt here", "add lemon at the end".

LoRA is **sticky notes for a big computer brain**. The big brain stays exactly as it was, and you only write a few tiny notes that nudge it toward the new job.

The notes are so small that you can keep lots of different sets, one for soups, one for cakes, one for spicy food, and swap them in and out of the same cookbook.
