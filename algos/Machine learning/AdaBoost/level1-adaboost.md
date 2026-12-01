# AdaBoost — Level 1: ELI5

> **Example problems:** Face detection (Viola–Jones), Binary classification with decision stumps, Spam filtering  ·  **Type:** Supervised — boosting (sequential ensemble of weak learners)  ·  **Guarantee:** Training error ≤ exp(−2γ²T) if every weak learner beats chance by γ (Freund–Schapire 1997); sensitive to label noise
> **Used for:** Combining many weak learners into a strong classifier by reweighting misclassified examples
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine playing "is there a face in this picture?" with a line of friends who each know only one tiny trick. One friend checks "are there two dark spots where eyes would be?" Another checks "is there a bright stripe down the middle, like a nose?" Each friend alone gets fooled a lot.

So you play in turns. After each friend guesses, you **circle the pictures they got wrong in big red marker**, and the next friend has to pay extra attention to the circled ones. At the end, everybody votes, and the friends who did best get a louder voice.

That's AdaBoost: lots of simple guessers, each one focusing on the mistakes of the ones before, voting together. The team is much smarter than any one friend.
