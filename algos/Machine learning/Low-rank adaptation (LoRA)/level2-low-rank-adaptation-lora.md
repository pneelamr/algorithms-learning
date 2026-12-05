# Low-rank adaptation (LoRA) — Level 2: ELI10

> **Example problems:** Fine-tuning a language model for a new task, Customizing an image generator to a style, Serving many task-specific adapters on one base model  ·  **Type:** Supervised — parameter-efficient fine-tuning  ·  **Guarantee:** No global-optimum guarantee; trains r·(d+k) parameters per adapted d×k weight instead of d·k; no extra inference latency once the update is merged (W + BA)
> **Used for:** Fine-tuning large pretrained models cheaply by learning a small low-rank update to frozen weights
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

Big language models like GPT-3 learn from huge amounts of text and end up with **billions of adjustable numbers** inside them (GPT-3 has 175 billion). Out of the box, they're good at many things. But often you want one to do a *specific* job well: answer customer questions about your product, write in your company's style, or turn English questions into database queries.

The classic way is **fine-tuning**: keep training the model on examples of the new job, adjusting *all* of its numbers a little. For a model the size of GPT-3, that's expensive:

- training needs enough computer memory to hold all 175 billion numbers *plus* extra bookkeeping for each one;
- every fine-tuned version is a full new copy, 350 gigabytes each. A hundred customers, a hundred copies: 35 terabytes.

**LoRA** (Hu et al., Microsoft, 2021) asks: does the model really need to change *everything* to learn a new job, or is the change actually simple?

## The analogy, expanded

Back to the cookbook with sticky notes.

- **The book stays untouched.** Every page is frozen. Nobody erases or rewrites anything.
- **The notes are small and simple.** A note doesn't rewrite a recipe; it gives a small, simple adjustment ("more salt" applies to many recipes at once).
- **Notes can be swapped.** Soup notes for one customer, cake notes for another, the same book underneath.
- **You can glue a note in permanently.** If you only ever cook soup, you can copy the adjustment into the page itself, so reading the book is as fast as before.

The surprising discovery behind LoRA is that, for many jobs, the change a big model needs really is that simple. It fits on a few sticky notes.

## The plain walk-through

Inside a language model, most of the work happens in big **tables of numbers** (called weight matrices). A table might have 12,288 rows and 12,288 columns: about 151 million numbers in one table.

1. **Freeze the original tables.** They won't change at all during training.
2. **Next to each chosen table, add two thin tables.** One is tall and skinny (12,288 rows but only, say, 4 columns), the other is short and wide (4 rows, 12,288 columns). Multiplied together, they make a full-size "change table", but one that can only express a *simple* change. The number of columns in the skinny table, here 4, is called the **rank**.
3. **Start the change at zero.** One of the two thin tables starts as all zeros, so at the beginning the model behaves exactly like the original.
4. **Train only the thin tables.** Show the model examples of the new job and adjust just the thin tables. Two thin tables of 12,288 × 4 hold about 98,000 numbers, instead of 151 million.
5. **Use it.** Either keep the thin tables on the side (and swap them for other jobs), or add their product into the original table once, so the model runs exactly as fast as before.

## Why it matters

- **Far fewer numbers to train.** On GPT-3, LoRA trained about **10,000 times fewer** numbers than full fine-tuning, and needed about **3 times less** graphics-card memory during training.
- **Tiny files.** One fine-tuned GPT-3 adaptation shrank from 350 gigabytes to about 35 megabytes. A hundred adaptations fit in about 354 gigabytes instead of 35 terabytes.
- **Just as good.** On the tasks tested in the paper, LoRA matched or beat full fine-tuning: for example 91.7% vs 89.5% on MultiNLI, a test of whether one sentence follows from another, using GPT-3.
- **No slowdown.** Once the change is added into the original tables, the model is as fast as the original. (Older add-on methods put extra layers in the model, which made every answer a bit slower.)
- **It's everywhere.** It's the standard way people customize open language models on a single graphics card, and a popular way to teach image generators a new art style or a particular character from a few dozen pictures.

## The honest caveats

- **It's a simple change, on purpose.** If the new job is very different from what the model already knows (a new language, say), a few sticky notes may not be enough, and full fine-tuning can learn more.
- **You still need the whole model.** Training must run through the entire frozen model, so you still need a fairly large computer, just much less than full fine-tuning. (A follow-up called QLoRA squeezes the frozen part to make it fit on one graphics card.)
- **Choices matter.** Which tables get notes, how big the notes are (the rank), and how fast to learn all change the result.
- **It can still forget.** LoRA tends to forget less of what the model already knew than full fine-tuning, but it can still drift if the training examples are narrow.
