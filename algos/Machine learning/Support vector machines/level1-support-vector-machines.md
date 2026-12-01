# Support vector machines — Level 1: ELI5

> **Example problems:** Text classification, Handwritten digit recognition, Protein / gene classification  ·  **Type:** Supervised — maximum-margin classification & regression (kernel)  ·  **Guarantee:** Convex quadratic program → global optimum; margin-based generalization bounds; O(n²)–O(n³) training for kernel SVMs
> **Used for:** Maximum-margin classification, nonlinear via kernels; strong on small-to-medium, high-dimensional data
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine red toy cars on one side of the playroom and blue toy cars on the other, and you want to lay down a road between them. You could squeeze a skinny road right past the red cars, but then one bump and a car rolls onto the wrong side.

A support vector machine lays down the **widest road it can** that still keeps all the reds on one side and all the blues on the other. Only the few cars parked right at the edge of the road decide where it goes; all the others could move around and the road wouldn't change.

People use it to sort letters into "junk mail" and "real mail": the widest road between the two piles makes the fewest mistakes on new letters.
