# BERT — Level 6: Researcher / frontier

> **Example problems:** Sentiment classification of reviews, Question answering (SQuAD), Named-entity recognition  ·  **Type:** Self-supervised — masked language modeling (pretraining + fine-tuning)  ·  **Guarantee:** No global-optimum guarantee; O(n²·d) per layer like any transformer encoder; fine-tuning adds only a small output layer
> **Used for:** Pretraining a bidirectional transformer encoder on masked-word prediction, then fine-tuning it for language-understanding tasks
> **Level 6 of 6** — researcher: successor models, retrieval and embeddings, BERTology, theory of masked pretraining, masked diffusion, masking in other modalities, open problems, references, related problems. See sibling files for other levels.

---

## 1. Position: the encoder that started "pretrain, then fine-tune"

BERT (Devlin, Chang, Lee & Toutanova; arXiv Oct 2018, NAACL 2019) set the template for 2019–2021 NLP. Every task got a pretrained encoder plus a small head, and a large literature ("BERTology") studied what the encoder knows. Since GPT-3, decoder-only LLMs have taken over open-ended and few-shot tasks. Encoder-only models remain the efficient default for **classification, tagging, retrieval and embeddings**, where one bidirectional pass is far cheaper than autoregressive generation. Meanwhile, BERT's masking objective has resurfaced in two places: as a *generative* model (masked diffusion) and as the dominant self-supervised recipe in vision and speech.

**Map of the field.**

```mermaid
flowchart TD
    PRE["Precursors: cloze 1953, denoising autoencoders 2008, word2vec 2013, ELMo 2018, GPT-1 2018, ULMFiT 2018"] --> BERT["BERT 2018: MLM + NSP, bidirectional encoder"]
    BERT --> REC["Better recipes: RoBERTa 2019, ALBERT 2020, SpanBERT 2020"]
    BERT --> OBJ["New objectives: XLNet 2019, ELECTRA 2020, DeBERTa 2021"]
    BERT --> SMALL["Compression: DistilBERT 2019, TinyBERT, MobileBERT 2020"]
    BERT --> MULTI["Multilingual and domain: mBERT, XLM-R 2020; BioBERT, SciBERT, CodeBERT"]
    BERT --> LONG["Long context: Longformer, BigBird 2020; ModernBERT 2024"]
    BERT --> RET["Retrieval and embeddings: monoBERT 2019, Sentence-BERT 2019, DPR, ColBERT 2020, SimCSE 2021, E5"]
    BERT --> PROBE["BERTology: probing, attention analysis 2019–2020"]
    BERT --> MOD["Masking in other modalities: wav2vec 2.0 2020, HuBERT 2021, BEiT, MAE 2022"]
    BERT --> DIFF["Masked diffusion LMs: D3PM 2021, MDLM, MD4 2024, LLaDA 2025"]
    BERT --> T5["Encoder–decoder span corruption: T5 2020"]
```

## 2. Successors, each fixing one weakness

| Weakness of BERT | Fix | Reference |
|---|---|---|
| Undertrained; static masks; NSP confounded with input format | 10× data (160 GB), larger batches, longer training, dynamic masking, no NSP | RoBERTa (Liu et al. 2019) |
| Parameter count; NSP too easy | Factorized embeddings, cross-layer weight sharing (ALBERT-large: 18M parameters vs BERT-large's 334M), sentence-order prediction | ALBERT (Lan et al. 2020) |
| Masked tokens predicted independently; [MASK] mismatch | Permutation language modelling with two-stream attention | XLNet (Yang et al. 2019) |
| Token masking is too local | Mask contiguous spans and predict them from the boundary tokens | SpanBERT (Joshi et al. 2020) |
| Only 15% of positions give a signal | A small generator fills masks; the encoder classifies *every* token as original or replaced. ELECTRA-Small trained on one GPU for 4 days beat GPT-1 on GLUE | ELECTRA (Clark et al. 2020) |
| Content and position mixed in one vector | Disentangled content/position attention; enhanced mask decoder; v3 adds ELECTRA-style training. A 1.5B DeBERTa was reported to edge past the SuperGLUE human baseline | DeBERTa (He et al. 2021; 2023) |
| Too slow for production | Distillation: about 97% of BERT-base's GLUE score with 40% fewer parameters | DistilBERT (Sanh et al. 2019) |
| 512-token limit; 2018-era architecture | RoPE, GeGLU, alternating local/global attention, unpadding, 8,192-token context, trillions of training tokens including code | ModernBERT (Warner et al., arXiv Dec 2024) *(details per its report)* |

**Multilingual and domain variants.** mBERT (104 languages, one shared vocabulary) shows surprising zero-shot cross-lingual transfer (Pires et al. 2019). XLM-R (Conneau et al. 2020) scales this to 100 languages and 2.5 TB of CommonCrawl, and documents the "curse of multilinguality": at fixed capacity, adding languages eventually hurts each one. Domain-adaptive pretraining helps consistently (Gururangan et al. 2020); examples are BioBERT, SciBERT, ClinicalBERT, LegalBERT and CodeBERT.

## 3. Retrieval and embeddings: where encoders still dominate

- **Cross-encoder reranking.** monoBERT (Nogueira & Cho 2019) scores [CLS] query [SEP] passage [SEP] jointly. It's accurate but costs one pass per candidate, so it is used to rerank a short list.
- **Bi-encoders.** Sentence-BERT (Reimers & Gurevych 2019) and DPR (Karpukhin et al. 2020) embed queries and documents separately, so retrieval becomes approximate nearest-neighbour search (*HNSW*). Contrastive objectives (in-batch negatives, hard negatives; SimCSE, Gao, Yao & Chen 2021) fix the anisotropy of raw BERT vectors.
- **Late interaction.** ColBERT (Khattab & Zaharia 2020) keeps one vector per token and scores with MaxSim, trading index size for accuracy. Learned sparse retrieval (SPLADE; Formal et al. 2021) uses the MLM head to produce term weights that live in an inverted index.
- **Benchmarks.** MTEB (Muennighoff et al. 2023) is the standard leaderboard. Encoder families (E5, GTE, BGE) were long the default; since 2024, embedders fine-tuned from decoder LLMs (e.g. E5-Mistral, Wang et al. 2024; NV-Embed) have topped it, at much higher inference cost. *Leaderboard positions change monthly, and some entries are suspected of training on benchmark-adjacent data.*

## 4. BERTology: what is inside, and how much to trust probes

- **Probing.** Linear or shallow classifiers on frozen layers recover POS, parse depth and coreference. Information appears roughly in pipeline order across layers: "BERT rediscovers the classical NLP pipeline" (Tenney, Das & Pavlick 2019). Syntax trees are linearly embedded as squared distances (structural probe; Hewitt & Manning 2019).
- **Attention heads.** Specific heads track direct objects, determiners and coreference (Clark et al. 2019). Many heads can be pruned with little loss (Michel et al. 2019).
- **Caveats.** Probe accuracy shows information is *decodable*, not that the model *uses* it. Control tasks (Hewitt & Liang 2019) and amnesic/causal probing (Elazar et al. 2021) address this. Attention weights are not faithful explanations by default (Jain & Wallace 2019; Wiegreffe & Pinter 2019). Synthesis: *A primer in BERTology* (Rogers, Kovaleva & Rumshisky 2020).
- **Factual knowledge.** Cloze queries such as "Dante was born in [MASK]" recover many relational facts without fine-tuning (LAMA; Petroni et al. 2019). Answers are sensitive to paraphrase, and some come from surface co-occurrence rather than knowledge (Kassner & Schütze 2020).

## 5. Theory of masked pretraining (stylized results)

- **What MLM learns.** Random-mask cloze objectives learn the conditional statistical dependencies between tokens, and those dependencies recover a substantial part of syntactic structure, which partly explains why syntax emerges without supervision (Zhang & Hashimoto 2021).
- **Why it helps downstream.** Under latent-variable data models (HMMs, topic models), the optimal masked or next-token predictor's features linearly encode the posterior over latent states, so a linear head on top recovers downstream labels tied to those latents. See Wei, Xie & Ma (2021) for HMM data, Saunshi, Malladi & Arora (2021) for next-word prediction, and Lee, Lei, Saunshi & Zhuo (2021) for reconstruction-based SSL under conditional independence.
- **Masking rate.** 15% is not special: Wettig et al. (2023) find about 40% better for large models, and argue that the corruption rate and the prediction rate play different roles.
- **Gap:** these analyses assume idealized data and optimal predictors. They don't explain fine-tuning dynamics, nor why BERT-scale models generalize from a few thousand labels. *Treat them as mechanisms, not explanations of the deployed model.*

## 6. Masked diffusion: BERT's objective as a generative model

Section 4 of Level 5 showed BERT defines no joint likelihood. That changes if the **masking rate is itself random** and the loss is reweighted:

- **Absorbing-state discrete diffusion** (D3PM; Austin et al. 2021) corrupts tokens to [MASK] progressively over time t ∈ [0, 1].
- With a linear schedule, its continuous-time ELBO reduces to a **weighted MLM loss**, E_t[(1/t) Σ_{masked i} −log p_θ(x_i | x_t)] with the masking rate t ∼ U(0, 1) (MDLM, Sahoo et al. 2024; MD4, Shi et al. 2024; Ou et al. 2024).
- **Generation** then unmasks tokens over several steps, in any order, with parallel decoding (MaskGIT; Chang et al. 2022, for images).
- **Scale.** LLaDA (Nie et al. 2025) reports an 8B masked-diffusion LM competitive with similarly sized autoregressive models on several benchmarks. *How this compares at frontier scale, and in inference cost per quality, is unresolved.*

So "BERT can't generate" is a statement about BERT's fixed 15% rate and unweighted loss, not about masked modelling itself. This links BERT to the *DDPM* entry.

## 7. Masking beyond text

- **Speech:** wav2vec 2.0 (Baevski et al. 2020) masks latent speech frames and solves a contrastive task over quantized targets; HuBERT (Hsu et al. 2021) predicts k-means cluster IDs of masked frames (see the *k-means* entry).
- **Vision:** BEiT (Bao et al. 2022) predicts discrete visual tokens of masked patches; MAE (He et al. 2022) masks 75% of image patches and reconstructs pixels, a much higher optimal ratio than text's 15%, reflecting the spatial redundancy of images. data2vec (Baevski et al. 2022) unifies the modalities with latent-target prediction.

## 8. Encoder vs decoder vs encoder–decoder

- **T5** (Raffel et al. 2020) compared objectives and architectures at fixed compute and found encoder–decoder models with BERT-style (span) denoising the strongest for transfer.
- **At scale, decoder-only won** for open-ended use: one objective, generation and in-context learning for free, and simpler scaling.
- **The modern niche for encoders** is cost-sensitive understanding and retrieval, where a 100M–400M-parameter encoder serves thousands of queries per second.
- *Whether a compute-matched modern encoder beats a decoder of the same size on classification and retrieval is still argued with conflicting evidence (2024–2025 papers point both ways).*

## 9. Open problems

1. **Principled sentence representations.** Raw contextual embeddings are anisotropic; contrastive fine-tuning fixes this empirically. A theory of which pretraining objective gives directly useful sentence geometry is missing.
2. **Optimal corruption.** Masking rate, span lengths, replacement mix and per-token weighting; the masked-diffusion view suggests random rates with ELBO weights, and the best schedule for representation quality (vs generation) is open.
3. **Unifying understanding and generation.** Can one model (masked diffusion, prefix-LM, encoder–decoder) be both the best encoder and a competitive generator at the same compute?
4. **Robust fine-tuning.** Seed instability on small data, feature distortion out of distribution, and shortcut learning (HANS-style heuristics) have mitigations but no complete theory.
5. **Long-document understanding.** Efficient bidirectional attention over 10⁴–10⁶ tokens without losing the cheap single-pass advantage.
6. **Faithful interpretation.** Moving from probing (decodability) to causal accounts of how encoders compute their predictions.
7. **Multilinguality.** Escaping the curse of multilinguality for low-resource languages: vocabulary allocation, capacity sharing, and cross-lingual alignment.

## 10. References (seminal → modern)

- Taylor, W. L. (1953). *"Cloze procedure": a new tool for measuring readability.*
- Vincent, P., Larochelle, H., Bengio, Y. & Manzagol, P.-A. (2008). *Extracting and composing robust features with denoising autoencoders.*
- Peters, M. et al. (2018). *Deep contextualized word representations.* (ELMo.)
- Howard, J. & Ruder, S. (2018). *Universal language model fine-tuning for text classification.* (ULMFiT.)
- Devlin, J., Chang, M.-W., Lee, K. & Toutanova, K. (2019). *BERT: pre-training of deep bidirectional transformers for language understanding.* NAACL.
- Liu, Y. et al. (2019). *RoBERTa: a robustly optimized BERT pretraining approach.*
- Yang, Z. et al. (2019). *XLNet: generalized autoregressive pretraining for language understanding.*
- Sanh, V., Debut, L., Chaumond, J. & Wolf, T. (2019). *DistilBERT, a distilled version of BERT.*
- Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: sentence embeddings using Siamese BERT-networks.*
- Tenney, I., Das, D. & Pavlick, E. (2019). *BERT rediscovers the classical NLP pipeline.*
- Hewitt, J. & Manning, C. D. (2019). *A structural probe for finding syntax in word representations.*
- Petroni, F. et al. (2019). *Language models as knowledge bases?*
- Lan, Z. et al. (2020). *ALBERT: a lite BERT for self-supervised learning of language representations.*
- Clark, K., Luong, M.-T., Le, Q. V. & Manning, C. D. (2020). *ELECTRA: pre-training text encoders as discriminators rather than generators.*
- Joshi, M. et al. (2020). *SpanBERT: improving pre-training by representing and predicting spans.*
- Raffel, C. et al. (2020). *Exploring the limits of transfer learning with a unified text-to-text transformer.* (T5.)
- Conneau, A. et al. (2020). *Unsupervised cross-lingual representation learning at scale.* (XLM-R.)
- Karpukhin, V. et al. (2020). *Dense passage retrieval for open-domain question answering.*
- Khattab, O. & Zaharia, M. (2020). *ColBERT: efficient and effective passage search via contextualized late interaction over BERT.*
- Rogers, A., Kovaleva, O. & Rumshisky, A. (2020). *A primer in BERTology: what we know about how BERT works.*
- He, P., Liu, X., Gao, J. & Chen, W. (2021). *DeBERTa: decoding-enhanced BERT with disentangled attention.*
- Gao, T., Yao, X. & Chen, D. (2021). *SimCSE: simple contrastive learning of sentence embeddings.*
- Austin, J. et al. (2021). *Structured denoising diffusion models in discrete state-spaces.* (D3PM.)
- He, K. et al. (2022). *Masked autoencoders are scalable vision learners.*
- Wettig, A., Gao, T., Zhong, Z. & Chen, D. (2023). *Should you mask 15% in masked language modeling?*
- Muennighoff, N., Tazi, N., Magne, L. & Reimers, N. (2023). *MTEB: massive text embedding benchmark.*
- Sahoo, S. et al. (2024). *Simple and effective masked diffusion language models.* (MDLM.)
- Warner, B. et al. (2024). *Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference.* (ModernBERT; arXiv.)
- Nie, S. et al. (2025). *Large language diffusion models.* (LLaDA; arXiv.)

## 11. Links to related problems

- **In this registry (machine learning):**
  - *Transformer (self-attention):* BERT is its encoder half without cross-attention.
  - *Generative pre-trained transformer (GPT):* the causal counterpart; GPT-1's fine-tuning recipe is what BERT made bidirectional.
  - *Logistic regression:* the classification head on [CLS]; linear probing *is* logistic regression on frozen features.
  - *Hierarchical navigable small world graphs (HNSW):* indexes BERT-family embeddings for dense retrieval.
  - *UMAP*, *DBSCAN*, *k-means:* visualize and cluster encoder embeddings (BERTopic); HuBERT uses k-means targets.
  - *Shapley additive explanations (SHAP):* token attributions for fine-tuned classifiers.
  - *Low-rank adaptation (LoRA):* parameter-efficient fine-tuning, justified by the low intrinsic dimension of BERT fine-tuning.
  - *Vision Transformer (ViT)* and *Contrastive language–image pre-training (CLIP):* the [CLS]-token encoder recipe applied to images and paired with text.
  - *Denoising diffusion probabilistic models (DDPM):* masked diffusion is the discrete-state cousin of Gaussian diffusion, with BERT's loss as its ELBO.
- **Beyond the registry:** denoising autoencoders, pseudo-likelihood estimation (Besag 1975), Markov random fields, cloze testing in psychometrics, information retrieval (BM25 vs learned sparse and dense retrieval).

*Uncertainty flags:* ModernBERT and LLaDA figures are from their own arXiv reports. Encoder-vs-decoder comparisons at matched compute are recent and conflicting. MTEB rankings are volatile and partly contaminated. The theoretical results in §5 hold for stylized generative models of text. DeBERTa's "above human" SuperGLUE result is a leaderboard macro-average with a narrow margin.
