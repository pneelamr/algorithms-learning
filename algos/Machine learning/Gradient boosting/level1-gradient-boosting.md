# Gradient boosting — Level 1: ELI5

> **Example problems:** House-price regression, Click-through-rate prediction, Learning to rank (search)  ·  **Type:** Supervised — boosting (stagewise additive trees)  ·  **Guarantee:** Functional gradient descent on a differentiable loss; greedy stagewise fit, no global optimum; overfits without shrinkage or early stopping
> **Used for:** High accuracy on tabular data by adding trees that fit the current errors (negative gradients)
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine you're trying to guess how heavy a big pumpkin is. Your first guess is just "about as heavy as a normal pumpkin". A friend looks and says, "it's bigger than normal, add some". Another friend says, "but it's a bit hollow, take a little off". Each friend doesn't start over; they only fix **what's still wrong** with the guess so far, and each fix is a small, careful nudge.

Gradient boosting works like that **line of friends**. A simple helper makes a guess, the next helper learns only the leftover mistake, the next learns what's still left, and so on, until the guess is very close.

People use it to guess house prices: start from an average price, then helpers add "bigger house, add money", "old house, take some off", and the small fixes add up to a good guess.
