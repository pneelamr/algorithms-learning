# Denoising diffusion probabilistic models (DDPM) — Level 2: ELI10

> **Example problems:** Image generation, Image inpainting and super-resolution, Text-to-image synthesis  ·  **Type:** Unsupervised — generative modeling (diffusion)  ·  **Guarantee:** Training maximizes a variational lower bound on log-likelihood (simplified to a noise-prediction squared error); no global-optimum guarantee; sampling needs T sequential network evaluations (T = 1000 in DDPM)
> **Used for:** Generating images, audio and other data by learning to reverse a gradual noising process
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

You have thousands of photos of faces, or cats, or bedrooms. Can a computer learn to make **new** ones that look just as real but never existed?

Drawing a whole realistic picture in one go is extremely hard. DDPM (Ho, Jain & Abbeel, 2020) breaks the job into a thousand easy steps: **never draw, only clean up**. Each step removes a little noise from a noisy picture. Chain enough clean-ups together, starting from pure noise, and you get a picture.

## The analogy, expanded

Think of a sandcastle on a beach.

- **Forward (the easy direction):** waves wash over it, one at a time. Each wave smooths it a tiny bit. After a thousand waves, it's flat sand, and every sandcastle ends up as the same kind of flat beach.
- **Backward (the clever direction):** imagine a robot that has watched millions of castles being washed away. Show it a slightly smoothed castle and it knows how to put back a few grains: "this bump was probably a tower".
- **Making something new:** give the robot flat sand and let it put back grains a thousand times. It builds *a* castle: not one it saw before, but one shaped like the castles it learned from.

In DDPM, the "waves" are random static (noise) added to the picture's pixels, and the robot is a neural network.

## The plain walk-through

**Part 1: make noisy practice pictures (no learning needed)**

1. **Take a real training picture**, with pixel brightnesses rescaled to run from −1 to +1.
2. **Pick a random step number** between 1 and 1,000. A small step means a little noise; step 1,000 means almost pure noise.
3. **Add exactly that much random noise.** There's a shortcut formula, so you can jump straight to step 637 without adding noise 637 times.

**Part 2: train the noise-spotter**

4. **Show the network the noisy picture and the step number**, and ask: "what noise was added?"
5. **Compare its guess with the real noise** (we know it, because we added it) and nudge the network to guess better.
6. **Repeat millions of times**, with different pictures, step numbers and noise.

**Part 3: make a new picture**

7. **Start with pure random static.**
8. **Ask the network what noise it sees, and remove a bit of it**, plus a pinch of fresh randomness so the result doesn't come out blurry.
9. **Repeat 1,000 times**, from the noisiest step down to the cleanest. Big shapes (where the face is, the colour of the background) get decided early; fine details (hair strands, eyelashes) get decided late.
10. **The result is a new picture.** Start from different static and you get a different picture.

## Why it matters

- **Stunning quality.** In 2020, DDPM came close to the best GANs (the previous champions) on standard image benchmarks, and improved versions beat them in 2021. Its successors power the famous text-to-image systems: DALL·E 2, Imagen and Stable Diffusion (all 2022).
- **Stable training.** GANs train two networks against each other, which often goes wrong. DDPM trains one network on a simple "guess the noise" quiz, which behaves well.
- **Flexible.** The same trained model can fill in missing parts of a photo (inpainting), sharpen a blurry one (super-resolution), or, with a text description guiding it, draw what you ask for.
- **Not just images.** Diffusion models now generate audio, video, 3-D shapes, robot motions, and even protein structures for drug design.

## The honest caveats

- **Slow to create.** A thousand clean-up steps means a thousand runs of a big network per picture. (Later methods cut this to tens of steps or even one or two.)
- **Hungry for compute.** Training on large image collections takes many GPUs for days or weeks.
- **It can copy.** Diffusion models sometimes reproduce near-exact training images, which raises privacy and copyright problems.
- **Fakes.** Realistic generated images can be used to deceive.
- **Hard to steer exactly.** It's easy to get *a* cat, harder to get *exactly* the cat you have in mind; getting text and hands right took years of improvements.
