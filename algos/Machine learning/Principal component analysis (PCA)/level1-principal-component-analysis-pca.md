# Principal component analysis (PCA) — Level 1: ELI5

> **Example problems:** Visualizing the Iris dataset in 2D, Eigenfaces (face recognition), Gene-expression visualization  ·  **Type:** Unsupervised — dimensionality reduction  ·  **Guarantee:** Exact: top-k covariance eigenvectors give the minimum-squared-error rank-k linear projection (Eckart–Young); O(nd² + d³)
> **Used for:** Compressing many correlated features into a few uncorrelated directions for visualization, denoising, and preprocessing
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine you shine a flashlight on a toy airplane so it makes a shadow on the wall. If the light points straight at the airplane's nose, the shadow is a small blob and nobody can tell what it is. If you turn the airplane sideways, the shadow shows the long body and both wings, and everyone can see it's an airplane.

PCA is a way of **turning things until their shadow shows the most**. A shadow is flat, so you lose a little, but you keep the view where everything is spread out and easy to tell apart.

People use it on flowers: they measure lots of things about each flower, which is too many to draw, and PCA finds the best "shadow" so the different kinds of flowers show up as separate groups on one flat picture.
