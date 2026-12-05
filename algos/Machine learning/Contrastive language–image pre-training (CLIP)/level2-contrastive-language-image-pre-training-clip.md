# Contrastive language–image pre-training (CLIP) — Level 2: ELI10

> **Example problems:** Zero-shot image classification, Text-to-image search, Guiding and filtering image generators  ·  **Type:** Self-supervised — contrastive representation learning (image–text)  ·  **Guarantee:** No global-optimum guarantee; the symmetric InfoNCE loss over a batch of N pairs costs O(N²·d), and log N minus the loss lower-bounds the image–text mutual information (van den Oord et al. 2018)
> **Used for:** Learning a shared embedding space for images and text from captioned images, enabling zero-shot classification and search
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

The usual way to teach a computer to recognize things in photos is to collect a huge pile of photos and have people label each one from a fixed list: "cat", "dog", "fire truck". ImageNet, the most famous such collection, needed years of work by thousands of paid online workers; its standard training set alone has 1.28 million photos labelled with 1,000 categories. And when you later need a label that wasn't on the list, say "skateboarder doing a kickflip", you have to start labelling again.

But the internet is already full of photos that come with words: captions, titles, alt-text. Nobody had to label them specially. **CLIP** (OpenAI, 2021) asks: can a computer learn to see just from photos and the text that people wrote next to them, and then recognize *anything you can describe in words*?

## The analogy, expanded

Think of the matching game again, but played in rounds.

- **Each round,** you get a stack of photos and their captions, all shuffled. Say 32,768 of each (CLIP really did use rounds that big).
- **Your job** is to match every photo with its own caption, and every caption with its own photo.
- **You get better** not by memorizing captions, but by noticing what words *mean*: "frisbee" goes with round flying discs, "sunset" with orange skies, "golden retriever" with a certain kind of fluffy dog.
- **The trick for later:** once you're good at this game, you can play it with captions you write yourself. Hold up a mystery photo and the cards "a photo of a dog", "a photo of a cat" and "a photo of a car", and you'll pick the right card. Nobody had to give you a special "dog lesson".

## The plain walk-through

1. **Collect pairs.** OpenAI gathered **400 million** (image, text) pairs from the internet.
2. **Two translators.** CLIP has an **image encoder** that turns a picture into a list of numbers (for example 512 numbers) and a **text encoder** that turns a sentence into a list of the same length. Think of each list as an arrow pointing in some direction.
3. **Compare everything with everything.** In each round, every photo's arrow is compared with every caption's arrow: how much do they point the same way? With 32,768 pairs, that's over a billion comparisons per round.
4. **Reward the right matches.** Training nudges both translators so each photo's arrow points *toward its own caption's arrow* and *away from all the others*. That's the "contrastive" part: you learn by contrast with the wrong answers.
5. **Repeat** over the 400 million pairs, 32 times through.
6. **Use it with no extra training ("zero-shot").** To sort photos into categories, write one sentence per category, like "a photo of a dog". Turn each sentence into an arrow, turn the photo into an arrow, and pick the sentence whose arrow points most nearly the same way.

## Why it matters

- **No special labelling needed.** Without using a single one of ImageNet's 1.28 million labelled training photos, CLIP got **76.2%** of ImageNet's test photos right. That matches a classic ResNet-50 network trained directly on those labelled photos.
- **Any label you can write.** Want to sort photos into "pizza", "taco" and "sushi"? Just write the words. This is the first item on the example list: zero-shot classification.
- **Search by description.** Turn a search phrase into an arrow and find the photos whose arrows point the same way: "a red bicycle leaning on a fence". That's text-to-image search.
- **It steers and checks image generators.** Image-making programs use CLIP-style text encoders to understand prompts, and CLIP scores are used to filter or rank generated images by how well they match the prompt.
- **It holds up better on unusual photos.** Compared with a regular ImageNet model of the same accuracy, CLIP's accuracy falls much less on sketches, cartoons and odd photos of the same objects.

## The honest caveats

- **It learns the internet's habits, good and bad.** Captions online carry stereotypes and mistakes, and CLIP picks them up.
- **Words can fool it.** A piece of paper saying "iPod" stuck on an apple can make CLIP call the apple an iPod. It learned to read text in images, maybe too well.
- **It's weak at counting and fine details.** "Three dogs" vs "four dogs", or telling apart closely related car models or flower species, is hard for it.
- **The sentence you write matters.** "a photo of a dog" works better than just "dog". Writing good label sentences is part of using CLIP.
- **Some words have two meanings.** ImageNet has both "crane" the bird and "crane" the machine; from the word alone, CLIP can't tell which you mean.
- **It needs a huge computer budget to train.** The biggest original models trained for 12 to 18 days on 256 to 592 graphics cards.
