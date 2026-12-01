# Multilayer perceptron (backpropagation) — Level 1: ELI5

> **Example problems:** XOR (non-linearly separable classification), Handwritten digit recognition (MNIST), Tabular regression  ·  **Type:** Supervised — neural network  ·  **Guarantee:** Universal approximator with one hidden layer (Cybenko 1989, Hornik 1991); training is non-convex, so gradient descent finds local minima / saddle points only
> **Used for:** Learning nonlinear functions from data with stacked layers trained by gradient descent
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Think of the stairs at home with a light switch at the bottom and another at the top. The light is on when exactly one switch is up. One helper who only looks at "how many switches are up?" can't get that right, because one switch up means on but two switches up means off.

So you ask a **team**. A few helpers each watch the switches and answer one small question, and a boss listens to the helpers and decides "light on" or "light off". When the boss gets it wrong, the mistake is passed **back** down the line: "you, speak up a bit more; you, a bit less." Everyone changes a tiny amount, and after lots of tries the team gets it right every time.

That team is a multilayer perceptron, and passing the mistake backwards so everyone can fix their part is called backpropagation.
