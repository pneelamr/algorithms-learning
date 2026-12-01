# Hidden Markov models (Baum–Welch) — Level 6: Researcher / frontier

> **Example problems:** Part-of-speech tagging, Speech recognition, Gene finding in DNA sequences  ·  **Type:** Probabilistic sequence model — unsupervised training (EM)  ·  **Guarantee:** Forward–backward and Viterbi are exact dynamic programs, O(N²T); Baum–Welch never decreases likelihood but reaches a local optimum only
> **Used for:** Modeling sequences driven by hidden states: scoring (forward), decoding (Viterbi), and learning parameters (Baum–Welch)
> **Level 6 of 6** — researcher: unsupervised tagging, spectral learning, EM theory, nonparametric and structured extensions, speech lineage, lower bounds, open problems, references. See sibling files for other levels.

---

## 1. Position: inference solved, learning still subtle

The HMM machinery dates from Baum and colleagues at IDA in the late 1960s (Baum & Petrie 1966; Baum et al. 1970). It reached speech recognition through Baker's DRAGON system (1975) and Jelinek's group at IBM (1976), and became textbook material with Rabiner's (1989) tutorial.

**In tagging**, Church (1988) and DeRose (1988) introduced supervised HMM taggers. Cutting, Kupiec, Pedersen & Sibun (1992) trained one with Baum–Welch from untagged text plus a lexicon. TnT (Brants 2000) marked the high point of the supervised approach, at about 96.7% accuracy on Penn Treebank WSJ.

**Successors.** Discriminative models then took over:

- maximum-entropy taggers (Ratnaparkhi 1996), MEMMs (McCallum, Freitag & Pereira 2000);
- CRFs (Lafferty, McCallum & Pereira 2001), the structured perceptron (Collins 2002);
- BiLSTM-CRF (Huang, Xu & Yu 2015; Lample et al. 2016);
- pretrained transformers, which sit around 97.5–98% on the same benchmark *(approximate; numbers vary with split and tokenization)*.

The HMM survives as the reference generative sequence model and as a component, and its forward–backward algorithm lives on inside CRFs and CTC.

Inference is closed: forward–backward and Viterbi are exact and near-optimal in the worst case (§7). Research concentrates on **learning**, meaning provable algorithms, the behaviour of EM, and priors, and on **scaling** to huge state spaces.

**Map of the field.** How the lines of work in this file connect:

```mermaid
flowchart TD
    BAUM["Baum et al. 1966–70: HMMs, forward–backward, Baum–Welch"]
    BAUM --> SPEECH["Speech: DRAGON 1975, IBM 1976, Rabiner tutorial 1989"]
    SPEECH --> HYB["Hybrid DNN-HMM (2012)"]
    HYB --> E2E["End to end: CTC 2006, RNN-T 2012, attention, Whisper 2022"]
    BAUM --> TAG["POS tagging: Church and DeRose 1988, Baum–Welch tagger 1992, TnT 2000"]
    TAG --> DISC["Discriminative successors: MEMM 2000, CRF 2001, structured perceptron 2002, BiLSTM-CRF"]
    BAUM --> LEARN["Learning theory"]
    LEARN --> EMF["Why EM fails at tag induction: Merialdo 1994, Johnson 2007"]
    LEARN --> SPEC["Spectral and tensor methods (2009–14)"]
    LEARN --> LOC["Local convergence of Baum–Welch (2017)"]
    BAUM --> EXT["Extensions: factorial, semi-Markov, HDP-HMM 2006, sticky HDP-HMM 2011"]
    BAUM --> BIO["Biology: profile HMMs 1994, HMMER, GENSCAN 1997, PSMC 2011"]
    BAUM --> SCALE["Scale: Viterbi O(TN²) optimal under conjectures (2017), large-state HMM language models (2020)"]
```

## 2. Why EM fails at unsupervised POS induction

- **Merialdo (1994).** Initializing from a supervised model and then running Baum–Welch on untagged text *lowered* tagging accuracy once more than a little labelled data was available. Maximum likelihood and tagging accuracy are different objectives.
- **Johnson (2007), "Why doesn't EM find good HMM POS-taggers?"** EM tends to spread tokens fairly evenly across states, whereas real tag frequencies are highly skewed, and a few tags take most word types. Bayesian estimation with sparse Dirichlet priors (variational Bayes or Gibbs sampling) helps substantially. Goldwater & Griffiths (2007) report similar gains with a fully Bayesian HMM.
- **Feature-rich emissions.** Berg-Kirkpatrick, Bouchard-Côté, DeNero & Klein (2010) replace multinomial emissions with log-linear ones (suffixes, capitalization), which is still trainable by EM with a gradient M-step.
- **Neural emissions.** Tran et al. (2016) use neural parameterizations. He, Neubig & Berg-Kirkpatrick (2018) model a Gaussian HMM in an invertibly transformed embedding space.
- **Spectral anchors.** Stratos, Collins & Hsu (2016) assume each tag has an "anchor" word unique to it, which gives a consistent spectral estimator.
- **Survey.** Christodoulopoulos, Goldwater & Steedman (2010) review two decades of methods and evaluation pitfalls: many-to-one vs one-to-one mapping, and V-measure.

## 3. Provable learning: method of moments and spectral algorithms

**Spectral learning.** Hsu, Kakade & Zhang (COLT 2009; JCSS 2012) learn an HMM's **observable-operator** representation (Jaeger 2000) from the low-order moments P(o₁), P(o₂, o₁) and P(o₃, x, o₁):

- Take an SVD of the pair matrix, then form Bₓ = (UᵀP_{3,x,1})(UᵀP_{2,1})⁺.
- It needs no iterations and has no local optima.
- Sample complexity is polynomial under rank conditions (O and A full column rank, π > 0) and inverse singular values.

**Parameter recovery.** Anandkumar, Hsu & Kakade (2012) and Anandkumar, Ge, Hsu, Kakade & Telgarsky (JMLR 2014) recover π, A and B themselves via tensor decomposition of third-order moments. Siddiqi, Boots & Gordon (2010) handle reduced-rank HMMs. Spectral estimates make good **initializations for EM**: moments get the model into the right basin, and EM restores statistical efficiency.

**Hardness and its edges.**

- *General hardness.* Without such conditions learning is hard. Terwijn (2002) gives cryptographic hardness for PAC-learning HMMs. Mossel & Roch (2006) relate learning certain HMMs to learning parity with noise, and give polynomial algorithms under non-singularity.
- *Overcomplete HMMs* (more states than symbols) are the main frontier. Sharan, Kakade, Liang & Valiant (2017) give polynomial-time algorithms for some overcomplete regimes and lower bounds for others *(conditions are technical; see the paper)*.

## 4. Theory of Baum–Welch itself

**Local analysis.**

- **Population and sample EM.** Balakrishnan, Wainwright & Yu (2017) built a general framework. If the population EM operator is contractive on a ball around the truth, sample EM converges geometrically to within statistical error.
- **Extension to HMMs.** Yang, Balakrishnan & Wainwright (2017) carry this over to the dependent data of HMMs, using truncated forward–backward, for models such as two-state Gaussian-emission HMMs.

**Global behaviour from random starts** is poorly understood. Even for i.i.d. Gaussian mixtures with three or more components, EM has bad local maxima that random initialization falls into with high probability (Jin et al. 2016; see the GMM entry). HMMs inherit that, plus temporal dependence.

**Online and streaming.** Online EM for HMMs (Cappé 2011) runs filtering recursions for the sufficient statistics. Stochastic variational inference for HMMs (Foti, Xu, Laird & Fox 2014) subsamples subchains with buffers that absorb boundary effects.

## 5. Bayesian, nonparametric and structured extensions

- **Infinite / HDP-HMM.**
  - Beal, Ghahramani & Rasmussen (2002) introduced the infinite HMM; Teh, Jordan, Beal & Blei (2006) put it on the hierarchical-Dirichlet-process footing.
  - The *sticky* HDP-HMM (Fox, Sudderth, Jordan & Willsky 2011) adds self-transition bias, which fixes rapid state switching (speaker diarization).
  - Beam sampling (Van Gael, Saatci, Teh & Ghahramani 2008) brings forward-filtering backward-sampling to the infinite case.
- **Richer structure.**
  - Factorial HMMs (Ghahramani & Jordan 1997): several chains, distributed state.
  - Input–output HMMs (Bengio & Frasconi 1995).
  - Hierarchical HMMs (Fine, Singer & Tishby 1998).
  - Hidden semi-Markov models with explicit durations (survey: Yu 2010).
  - Switching linear dynamical systems.
- **Biology.**
  - Profile HMMs for protein families (Krogh, Brown, Mian, Sjölander & Haussler 1994); HMMER (Eddy 1998), whose HMMER3 is accelerated by heuristic filters (Eddy 2011).
  - Gene finding with generalized (semi-Markov) HMMs: GENSCAN (Burge & Karlin 1997).
  - Pair HMMs for alignment (Durbin, Eddy, Krogh & Mitchison 1998).
  - Genome-wide HMMs in population genetics: the Li–Stephens haplotype-copying model (2003), PSMC (Li & Durbin 2011).

## 6. Speech: from GMM-HMM to end-to-end

1. **GMM-HMM** systems (e.g. HTK) were trained by Baum–Welch, then by discriminative criteria such as MMI and MPE (Povey & Woodland 2002).
2. **Hybrid DNN-HMM** systems (Hinton et al. 2012; Dahl, Yu, Deng & Acero 2012) replaced the GMM emissions with neural-network posteriors divided by state priors, keeping the HMM topology and Viterbi decoding (Kaldi: Povey et al. 2011; lattice-free MMI: Povey et al. 2016).
3. **End-to-end systems** came next:
   - CTC (Graves, Fernández, Gomez & Schmidhuber 2006), whose loss is computed by a forward–backward recursion over a blank-augmented label lattice;
   - RNN-Transducer (Graves 2012);
   - attention encoder–decoders (Chan, Jaitly, Le & Vinyals 2016);
   - large weakly supervised transformers (Radford et al., Whisper, 2022).

CTC is structurally an HMM-like model with conditionally independent frame outputs. *That is an analogy at the level of the dynamic program, not an equivalence of models.*

## 7. Scale and complexity frontiers

- **Huge state spaces.** Chiu & Rush (2020) trained HMM language models with tens of thousands of states, using blocked emission sparsity and state dropout, and substantially narrowed the perplexity gap to neural LMs without closing it *(figures from the paper; check for exact settings)*. Low-rank transition parameterizations make each step O(NR) instead of O(N²) (Chiu, Deng & Rush 2021).
- **Viterbi lower bound.** Backurs & Tzamos (ICML 2017) prove that the O(TN²) Viterbi runtime is optimal up to subpolynomial factors, even with few distinct observations, under the APSP and max-weight k-clique hardness conjectures. They also give a 2^{Ω(√log N)} speedup when the HMM has few distinct transition probabilities.
- **Other speedups.**
  - Compression-based acceleration exploits repeated substrings (Lifshits, Mozes, Weimann & Ziv-Ukelson 2009).
  - Distance-transform tricks apply to structured transitions (Felzenszwalb, Huttenlocher & Kleinberg 2003).
- **Hard neighbouring problems.**
  - Finding the most probable *label* sequence, when several states share a label so that paths must be summed, is NP-hard (Brejová, Brown & Vinař 2007, building on Lyngsø & Pedersen's 2002 hardness of the closely related most-probable-string problem), so Viterbi is a proxy there.
  - Comparing two HMMs, for example by the L1 distance between their distributions, is hard as well (Lyngsø & Pedersen 2002) *(formulations vary)*.
- **Linear recurrences.** Modern state-space sequence models (S4, Mamba) and linear RNNs share the HMM forward pass's form, a linear recurrence on a latent vector with input-dependent transforms. *This is a structural analogy; those models are not probabilistic HMMs.*

## 8. Open problems

1. **Overcomplete and degenerate HMMs.** Tight conditions and sample complexity for learning when N > M or when rank conditions fail, and closing the gap between known algorithms and lower bounds.
2. **Global convergence of Baum–Welch.** Characterize basins of attraction and the success probability of random restarts, and explain why EM works well for some structured topologies (left-to-right speech models) and poorly for unsupervised tagging.
3. **Model order.** Consistent, practical selection of N. Penalized-likelihood order estimators have consistency results under conditions (e.g. Gassiat & Boucheron 2003), but practice still relies on BIC, held-out likelihood or nonparametric priors.
4. **Unsupervised structure that matches human categories.** Closing the gap between induced and gold tags, and agreeing on evaluation, since many-to-one mappings reward many states.
5. **Exactly-inferable models at neural scale.** Can very large or low-rank HMMs match neural language models while keeping exact marginals and calibrated uncertainty?
6. **Misspecification.** Behaviour and calibration of posteriors γ when the true process has long memory or non-geometric durations.
7. **Sub-quadratic inference for structured A.** Which transition families (low-rank, banded, distance-based, sparse plus low-rank) admit provably faster exact or approximate forward–backward, and with what error?

## 9. References (seminal → modern)

- Baum, L. E. & Petrie, T. (1966). *Statistical inference for probabilistic functions of finite state Markov chains.*
- Baum, L. E., Petrie, T., Soules, G. & Weiss, N. (1970). *A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains.*
- Viterbi, A. J. (1967). *Error bounds for convolutional codes and an asymptotically optimum decoding algorithm.*
- Baum, L. E. (1972). *An inequality and associated maximization technique in statistical estimation for probabilistic functions of Markov processes.*
- Dempster, A., Laird, N. & Rubin, D. (1977). *Maximum likelihood from incomplete data via the EM algorithm.*
- Wu, C. F. J. (1983). *On the convergence properties of the EM algorithm.*
- Rabiner, L. R. (1989). *A tutorial on hidden Markov models and selected applications in speech recognition.*
- Merialdo, B. (1994). *Tagging English text with a probabilistic model.*
- Krogh, A. et al. (1994). *Hidden Markov models in computational biology: applications to protein modeling.*
- Burge, C. & Karlin, S. (1997). *Prediction of complete gene structures in human genomic DNA.*
- Ghahramani, Z. & Jordan, M. I. (1997). *Factorial hidden Markov models.*
- Durbin, R., Eddy, S., Krogh, A. & Mitchison, G. (1998). *Biological Sequence Analysis.*
- Brants, T. (2000). *TnT — a statistical part-of-speech tagger.*
- Lafferty, J., McCallum, A. & Pereira, F. (2001). *Conditional random fields.*
- Beal, M., Ghahramani, Z. & Rasmussen, C. (2002). *The infinite hidden Markov model.*
- Graves, A. et al. (2006). *Connectionist temporal classification.*
- Johnson, M. (2007). *Why doesn't EM find good HMM POS-taggers?*
- Goldwater, S. & Griffiths, T. (2007). *A fully Bayesian approach to unsupervised part-of-speech tagging.*
- Allman, E., Matias, C. & Rhodes, J. (2009). *Identifiability of parameters in latent structure models with many observed variables.*
- Hsu, D., Kakade, S. & Zhang, T. (2012; COLT 2009). *A spectral algorithm for learning hidden Markov models.*
- Fox, E., Sudderth, E., Jordan, M. & Willsky, A. (2011). *A sticky HDP-HMM with application to speaker diarization.*
- Hinton, G. et al. (2012). *Deep neural networks for acoustic modeling in speech recognition.*
- Anandkumar, A., Ge, R., Hsu, D., Kakade, S. & Telgarsky, M. (2014). *Tensor decompositions for learning latent variable models.*
- Backurs, A. & Tzamos, C. (2017). *Improving Viterbi is hard: better runtimes imply faster clique algorithms.*
- Yang, F., Balakrishnan, S. & Wainwright, M. (2017). *Statistical and computational guarantees for the Baum–Welch algorithm.*
- Sharan, V., Kakade, S., Liang, P. & Valiant, G. (2017). *Learning overcomplete HMMs.*
- Chiu, J. & Rush, A. (2020). *Scaling hidden Markov language models.*

## 10. Links to related problems

- **In this registry (machine learning):**
  - *Naive Bayes:* the single-position special case; an HMM is Naive Bayes chained by a Markov prior over classes.
  - *EM for Gaussian mixture models:* the same EM template for i.i.d. data; Gaussian or GMM emissions give continuous-observation HMMs.
  - *k-means:* hard-assignment analogue of EM, as Viterbi training is of Baum–Welch.
  - *Logistic regression:* its sequence generalization, the linear-chain CRF, is the discriminative counterpart of the HMM and reuses forward–backward for its gradient.
  - *Multilayer perceptron:* supplies emission scores in hybrid DNN-HMM speech systems and neural HMMs.
  - *Principal component analysis:* the SVD step in spectral HMM learning; probabilistic PCA is the static analogue of a linear dynamical system.
- **Continuous-state cousin:** linear dynamical systems. The Kalman filter (1960) is forward filtering and the Rauch–Tung–Striebel smoother (1965) is forward–backward; particle filters handle nonlinear cases.
- **Grammar generalization:** the inside–outside algorithm for probabilistic context-free grammars (Baker 1979; Lari & Young 1990) generalizes forward–backward from chains to trees.
- **Decision-making:** in POMDPs the belief state is exactly the normalized forward vector.
- **Automata:** weighted finite-state transducers and semiring parsing.

*Uncertainty flags:* accuracy figures for taggers (§1) depend on data split and tokenization and are quoted approximately. Conditions in the spectral and overcomplete learning results (§3) are technical and summarized loosely. The statement that EM spreads tokens evenly across states paraphrases Johnson's (2007) empirical finding, not a theorem. The S4/Mamba and CTC connections are structural analogies. Results on the hardness of HMM comparison and labeling (§7) depend on the exact problem formulation.
