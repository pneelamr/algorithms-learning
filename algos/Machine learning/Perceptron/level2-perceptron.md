# Perceptron — Level 2: ELI10

> **Example problems:** Learning AND / OR logic gates, Spam vs. not-spam, Linearly separable two-class data  ·  **Type:** Supervised — linear binary classification (online)  ·  **Guarantee:** Converges in ≤ (R/γ)² mistakes if the data are linearly separable with margin γ (Novikoff 1962); never converges otherwise
> **Used for:** Learning a linear decision boundary online by correcting mistakes; the building block of neural networks
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A light should turn on **only when both switches are on**. Computer people call that rule **AND**. Another rule, **OR**, turns the light on when **at least one** switch is on. Here are both, written as tables:

| Switch 1 | Switch 2 | AND | OR |
|---|---|---|---|
| off | off | off | off |
| off | on | off | on |
| on | off | off | on |
| on | on | **on** | on |

Could a machine **learn** the AND rule just from these four examples, without anyone writing the rule for it? In 1958 Frank Rosenblatt described a machine that learns from examples like these: the **perceptron**. It's one of the oldest ideas in machine learning, and a simplified model of a single brain cell (neuron).

## The analogy, expanded

Think of the perceptron as a tiny **voting committee**:

- Each input (each switch) gets a **vote weight**: how much "on" for that switch pushes toward a yes.
- There's also a **starting lean**, called the **bias**: how much the committee leans toward yes or no before looking at anything.
- To decide, the committee adds up: the starting lean, plus the weight of every switch that's on. If the total is **above zero**, it says **yes** (light on). If it's below zero, it says **no**.

Learning is just fixing the committee after it embarrasses itself:

- It said **no** but should have said **yes**? Give more weight to the switches that were on, and lean a bit more toward yes.
- It said **yes** but should have said **no**? Take weight away from the switches that were on, and lean a bit more toward no.
- It got it **right**? Change nothing.

## The plain walk-through

1. **Start with all weights at zero** and no lean. The committee has no opinion yet.
2. **Show one example**, such as "switch 1 on, switch 2 on → light on".
3. **Let it guess** by adding up the votes.
4. **If it's wrong, nudge** the weights and the lean toward the right answer, as above. If it's right, leave everything alone.
5. **Go through all the examples again and again.** One full pass is called an **epoch**.
6. **Stop** when it gets a whole epoch right.

For AND, starting from zero and going through the four rows in order, the perceptron makes 18 mistakes over 8 epochs and then gets everything right in the 9th. It ends up with weights 3 and 2 and a lean of −4. Check the hardest case: with both switches on, the total is 3 + 2 − 4 = **1**, above zero, so the light turns on. With only switch 1 on, the total is 3 − 4 = **−1**, below zero, so the light stays off. (Level 3 does every step.) For OR it needs only 9 mistakes.

## Why it matters

- **It learns from mistakes, one example at a time.** That's called **online** learning. It suits data that arrives as a stream, like emails coming in all day.
- **It's guaranteed to finish when a straight line can do the job.** If some straight line (or flat surface, with more inputs) splits the yeses from the noes, the perceptron is mathematically certain to find one after a limited number of mistakes.
- **Spam filters can work this way.** Each word gets a weight: "winner" and "free" get positive weights (spammy), and your friend's name gets a negative one. The email's total score decides spam or not, and every mistake nudges the word weights.
- **It's the ancestor of neural networks.** A modern deep network is many perceptron-like units stacked in layers, with the hard yes/no swapped for a smooth version so the whole stack can learn together.

## The honest caveats

- **Straight lines only.** The perceptron can only learn rules where a single straight line separates yes from no. **XOR** ("exactly one switch on") is the famous failure: no straight line splits it. On XOR the perceptron gets every example wrong in every epoch and comes back to exactly where it started, forever. Minsky and Papert's 1969 book *Perceptrons* made this kind of limitation famous.
- **It never stops if the job is impossible.** It has no built-in way to notice "this can't be done". You have to cap the number of epochs yourself.
- **Any working line will do.** It stops at the first line that gets every example right, even if that line passes very close to some examples. Later methods, such as support vector machines, look for the line with the most breathing room.
- **Yes or no, no confidence.** It doesn't say *how sure* it is. Logistic regression, a close relative, gives probabilities instead.
- **Order matters.** Showing the examples in a different order can lead to a different final line, though every final line still gets every example right when a line exists.
