# Vision Transformer (ViT) — Level 2: ELI10

> **Example problems:** Image classification (ImageNet), Medical image classification, Backbone for detection and segmentation  ·  **Type:** Supervised — image classification (transformer architecture)  ·  **Guarantee:** No global-optimum guarantee; attention costs O(N²·d) for N = HW/P² patches; weaker built-in assumptions than CNNs, so it needs large-scale pretraining to match them (Dosovitskiy et al. 2021)
> **Used for:** Applying a standard transformer to images by treating fixed-size patches as tokens
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

**ImageNet** is a famous collection of over a million photos, each labelled with one of **1,000** things: "tabby cat", "golden retriever", "fire truck", "flagpole", "balance beam", and so on. The challenge is to build a program that looks at a new photo and names the right thing.

For about ten years the best programs were **convolutional networks** (CNNs). A CNN slides a small window across the picture, a bit like reading with a magnifying glass, and builds up from edges to shapes to whole objects.

Meanwhile, in language, a different design called the **Transformer** took over: it's the engine inside chatbots and translators. A Transformer reads a sentence as a list of word pieces and lets every word look at every other word at once. In 2020 a team at Google asked: **what if we fed a picture to a Transformer as if it were a sentence?** The answer is the Vision Transformer, ViT for short.

## The analogy, expanded

Back to the stickers.

- **Cut the photo into a grid of squares.** A standard ImageNet photo is 224 × 224 dots of colour (pixels). ViT cuts it into squares 16 pixels wide, which gives a 14 × 14 grid: **196 stickers**.
- **Write where each sticker came from on its back.** Once the stickers are in a pile, you can't tell which was top-left and which was bottom-right, so each one gets a "position tag".
- **Add one blank "reporter" card.** It holds no picture. Its job is to listen to all the stickers and write the final answer.
- **Let everyone talk, many rounds.** In each round, every card asks every other card a question, pays the most attention to the cards whose answers fit, and updates its own notes. A sticker showing an ear learns there's a whisker sticker nearby. The reporter card gathers the big picture.
- **The reporter announces the answer.** After the last round, the reporter's notes are turned into a score for each of the 1,000 things, and the highest score wins.

## The plain walk-through

1. **Chop:** split the 224 × 224 photo into 196 squares of 16 × 16 pixels.
2. **Flatten:** each square has 16 × 16 pixels × 3 colours = 768 numbers. Line them up into one long list.
3. **Translate:** multiply each list by a learned table to get the square's "word": a list of numbers the Transformer understands.
4. **Tag positions:** add a learned position pattern to each square's word, so "top-left" and "bottom-right" look different.
5. **Add the reporter:** put one extra learned word, called the **class token**, at the front. Now the list has 197 words.
6. **Run the Transformer:** 12 rounds (layers) of "everyone looks at everyone" (attention) followed by a small thinking step for each word.
7. **Read the answer:** take the class token's final notes, turn them into 1,000 scores, and pick the top one.
8. **Learn from mistakes:** during training, compare the guess with the true label and nudge every table a little so the right answer scores higher next time. Repeat over millions of photos.

## Why it matters

- **One design for everything.** The same Transformer that handles words now handles pictures. That makes it easy to build programs that mix them, like those that answer questions about photos or draw pictures from descriptions.
- **It gets better with more data.** Trained on 300 million photos first, the biggest ViT in the original paper reached **88.6%** accuracy on ImageNet. That tied the best CNN of the day (88.5%) while using about a fifth of its computer time.
- **It sees the whole picture from the start.** A CNN's magnifying glass needs many layers before the top-left corner can "talk" to the bottom-right corner. In ViT, any square can look at any other square in the very first round.
- **It's everywhere now.** ViT-style backbones are used for medical scans, satellite photos, self-driving cameras, and as the "eyes" of systems such as CLIP (next in this list) and image-understanding chatbots.

## The honest caveats

- **It's hungry for data.** A CNN comes with built-in hints about pictures: nearby pixels belong together, and a cat is a cat whether it's on the left or right. ViT has almost none of those hints and has to learn them. Trained only on ImageNet's 1.3 million photos, the original ViT did *worse* than a good CNN. It only pulled ahead after first training on much bigger collections. (Later recipes with heavy data shuffling and tricks closed much of that gap.)
- **Small squares get expensive fast.** Every square looks at every other square, so doubling the number of squares makes that step four times the work. That's why the squares are 16 pixels wide, not 1.
- **Fine detail can get lost.** Something smaller than a square, like a tiny crack in an X-ray, gets squeezed into one square's numbers along with everything around it.
- **Position tags are learned for one photo size.** Feed it a bigger photo and there are more squares than tags; the tags have to be stretched to fit.
