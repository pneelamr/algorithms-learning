# k-means — Level 2: ELI10

> **Example problems:** Customer segmentation, Image color quantization, Document clustering  ·  **Type:** Unsupervised — clustering  ·  **Guarantee:** Lloyd iterations never increase the objective and terminate, but reach a local optimum only; k-means++ seeding is O(log k)-competitive in expectation
> **Used for:** Partitioning unlabeled data into k compact groups around centroids
> **Level 2 of 6** — for a curious beginner: the analogy expanded, a plain walk-through, and why it matters. See sibling files for other levels.

---

## The question this answers

A shop knows two things about each of its customers: **how often they visit** each month and **how much they spend per visit**. It has thousands of customers and wants to send different offers to different *kinds* of customer. But nobody has labeled the customers with a "kind". The shop doesn't even know what the kinds are.

k-means finds the kinds for you. You tell it **how many groups** you want (that's the **k**), and it splits the customers into k groups so that the customers within each group are as similar to each other as possible. Maybe one group turns out to be "comes rarely, spends little", another "comes all the time, small baskets", and a third "comes rarely, spends a lot". The shop then decides what to call each group and what offer to send.

## The analogy, expanded

Back to the ice-cream trucks in the park. Each child is a customer; where they stand in the park is their (visits, spending) pair. Customers who behave alike stand near each other.

- **Each truck is a group's centre.** In k-means it's called a **centroid**: the average customer of that group.
- **Children go to the nearest truck.** Every customer joins the group whose centre is closest.
- **Trucks move to the middle of their crowd.** Each centre moves to the average position of the customers who chose it.
- **Repeat.** After a truck moves, some children are now closer to a different truck and switch. Then the trucks move again.

Every round, the total walking distance (strictly, the total of the *squared* distances) can only go down or stay the same. Eventually nobody switches, the trucks stop moving, and you're done.

## The plain walk-through

1. **Choose k**, the number of groups. Say 3.
2. **Drop k starting centres.** The simplest way is to pick k customers at random and use their positions.
3. **Assign:** every customer joins the group of its nearest centre.
4. **Update:** move each centre to the average (the middle) of its group's customers.
5. **Repeat steps 3 and 4** until no customer changes group.
6. **Read the result:** each group's centre describes a "typical" customer of that kind, for example "2 visits a month, about $20 a visit".

On a small example with 9 customers (Level 3), k-means finds the three natural groups in just two rounds, even when all three starting centres are picked from the same corner.

## Why it matters

- **It finds structure without labels.** You don't need anyone to sort examples by hand first. That's what "unsupervised" means.
- **It's fast.** Each round is just "measure distances, take averages", so k-means handles millions of points easily.
- **It shrinks information.** Replacing each item by its group's centre is a compact summary. **Image colour quantization** does exactly this: cluster a photo's millions of pixel colours into, say, 16 groups, and repaint every pixel with its group's centre colour. The picture looks almost the same with far fewer colours.
- **It organizes text.** Turn each document into numbers (how often each word appears) and k-means groups documents about similar topics.
- **It's a building block.** Many other methods use k-means inside them, for example to build search indexes or to get a first rough guess for more careful clustering.

## The honest caveats

- **You must choose k.** k-means can't tell you how many groups there "really" are. A common trick is to try several k and look for the point where adding another group stops helping much (the "elbow").
- **The start matters.** A bad set of starting centres can leave k-means stuck with a poor answer: one centre in the empty space between two groups, and two centres fighting over one group. The usual fixes are to run it several times from different starts and keep the best, and to choose starting centres that are spread out (**k-means++**).
- **Units matter.** If spending is written in cents and visits as plain counts, spending numbers are huge and k-means will group customers by spending alone. Rescale the features first.
- **It likes round blobs.** k-means draws straight borders halfway between centres, so it struggles with long, curved or very uneven groups. Other methods, such as DBSCAN, handle those.
- **Outliers pull centres.** One customer who spends $10,000 drags a centre toward them, because averages are sensitive to extreme values.
