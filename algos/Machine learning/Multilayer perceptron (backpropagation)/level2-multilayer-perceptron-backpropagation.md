# Multilayer perceptron (backpropagation) — Level 2: ELI10

> **Example problems:** XOR (non-linearly separable classification), Handwritten digit recognition (MNIST), Tabular regression  ·  **Type:** Supervised — neural network  ·  **Guarantee:** Universal approximator with one hidden layer (Cybenko 1989, Hornik 1991); training is non-convex, so gradient descent finds local minima / saddle points only
> **Used for:** Learning nonlinear functions from data with stacked layers trained by gradient descent
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A staircase light has two switches, one at the bottom and one at the top. Each switch is either down (0) or up (1), and the light is on when **exactly one** of them is up:

| Bottom | Top | Light |
|---|---|---|
| 0 | 0 | off |
| 0 | 1 | **on** |
| 1 | 0 | **on** |
| 1 | 1 | off |

This rule is called **XOR** ("exclusive or"). It looks too simple to be hard, but it defeated an important early learning machine, the **perceptron**. A perceptron gives each input an importance score, adds them up and says "on" if the total is big enough. Try it: if one switch up is enough to switch the light on, then two switches up is an even bigger total, so the light should be on too. It isn't. No choice of scores works. Drawn on paper, the four cases sit on the corners of a square with "on" corners diagonally opposite, and a perceptron can only split the page with **one straight line**. No straight line puts both "on" corners on one side and both "off" corners on the other.

## The analogy, expanded

Instead of one decision-maker, use a **team in layers**:

- **The helpers (the hidden layer).** Each helper looks at both switches and answers one small yes/no-ish question of its own, for example "is *at least one* switch up?" or "are *both* switches up?"
- **The boss (the output layer).** The boss never sees the switches. It only hears the helpers' answers and combines them: "light on if *at least one* is up but *not both*." That's XOR.

Each helper and the boss is just a little perceptron. Stacking them is what gives the team its power: the helpers turn the problem into a new one the boss *can* solve with a straight line.

The catch: nobody tells the helpers which questions to ask. They have to **discover** good questions from examples. That's where backpropagation comes in.

## The plain walk-through

Every helper and the boss has a few dials (weights). Start them at small random settings, then repeat:

1. **Show an example.** Feed in the two switches, say bottom = 1, top = 0.
2. **Forward pass.** Each helper turns its dials on the inputs and produces a number between 0 and 1. The boss does the same with the helpers' numbers and produces its guess, say 0.6 ("probably on").
3. **Measure the mistake.** The right answer was 1 (on), so the boss was 0.4 short.
4. **Backward pass (backpropagation).** The boss works out how much each of its dials contributed to the mistake and nudges each one to make the guess better. Then it passes the blame back: "helper 1, I was listening to you a lot and you were too quiet, so your share of the blame is this much." Each helper uses its share to nudge its own dials.
5. **Repeat** for all four examples, thousands of times. Every nudge is tiny, so the team slowly slides toward getting every example right.

Typically, nothing much happens for a while, then the team suddenly "gets it" and the mistakes drop fast. In the worked example at Level 3, the outputs hover near 0.5 for about 500 rounds, then within a few hundred more rounds they become almost exactly 0, 1, 1, 0.

## Why it matters

- **It learns shapes a straight line can't.** XOR is the smallest example. Real data, such as telling a handwritten 3 from an 8, is full of curves and combinations, and a stack of layers can bend its decision boundary to follow them.
- **It finds its own features.** Nobody told the helpers to look for "at least one" or "both". For handwritten digits, the first layer learns to spot strokes and edges by itself, and later layers combine those into loops and corners.
- **One recipe, many jobs.** The same forward-then-backward loop trains networks that recognise digits (the MNIST dataset of 70,000 handwritten digits), predict house prices from a table of numbers, or translate languages. Backpropagation is the engine under almost all of modern deep learning.

## The honest caveats

- **It can get stuck.** With only two helpers, roughly 1 in 5 random starting settings in our experiments ended up answering two of the four XOR cases with a shrug (0.5) instead of learning the rule. Using more helpers than strictly needed makes this rare.
- **It needs examples and patience.** Even 4 examples took about a thousand rounds. Big problems need lots of data and a lot of computing.
- **It's hard to explain.** For XOR you can read off what each helper learned. For a network with millions of dials, nobody can fully say why it made a particular decision.
- **Many knobs.** How many helpers, how many layers, how big each nudge should be: these have to be chosen by trying, and bad choices make training slow or unstable.
