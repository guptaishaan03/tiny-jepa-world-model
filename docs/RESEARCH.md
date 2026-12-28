# Research pass — approaches considered before building

Standing rule for Ishaan's projects: evaluate a shortlist first, test the risky
choice, then build the winner. This was a pragmatic pass (an afternoon, not a
literature review). 13 candidate approaches across framework, data, model
shape, and evaluation design.

## Framework

| # | Approach | Verdict |
|---|----------|---------|
| 1 | **PyTorch (CPU wheel)** | **WINNER.** Actually installed and imported in this VM (`torch 2.16.0+cpu`, ~90 s install). The most adoptable choice for an AI engineer: the code reads like the V-JEPA ecosystem's code. |
| 2 | NumPy MLP, hand-written Adam | Fallback. Zero install risk, but hand-rolled conv backprop is error-prone and nobody adopts it. Kept only if PyTorch had failed. |
| 3 | JAX / Flax | Rejected. Extra install weight, smaller hiring-pool familiarity, no benefit at this scale. |
| 4 | TensorFlow / Keras | Rejected. Heavier install than PyTorch CPU, and the JEPA reference code (Meta's V-JEPA) is PyTorch. |

## Data source

| # | Approach | Verdict |
|---|----------|---------|
| 5 | **Synthetic bouncing ball, generated in-repo** | **WINNER.** No downloads, no licences, deterministic seeds, and — decisive — we control the physics, so we can generate *impossible* events on demand and prove they break specific rules. |
| 6 | Moving MNIST (download) | Rejected. Digits bounce linearly with no gravity; needs a download; digits overlapping create ambiguous "impossible" cases. |
| 7 | Real video (Kinetics / Something-Something clips) | Rejected for v1. Download size, licensing, and no ground-truth physics, so "impossible" would have to be faked with edits. Right step for v2 (see REPORT roadmap). |
| 8 | IntPhys benchmark data (download) | Rejected for v1. It is the real benchmark behind the reel's numbers, but it is a large external download; v1 instead *recreates its test design* (possible vs impossible, surprise-based) in miniature. |

## Model shape

| # | Approach | Verdict |
|---|----------|---------|
| 9 | **Small CNN encoder + MLP predictor, prediction in embedding space, stop-gradient target + VICReg-style variance term** | **WINNER.** This is JEPA in miniature: encoder summarises a frame, predictor guesses the next summary, loss never touches pixels. The variance term is the anti-collapse guard (see README). |
| 10 | Vision Transformer encoder | Rejected for v1. Overkill for 32×32 single-ball frames; slower on CPU; harder for a beginner reader to follow. |
| 11 | Pixel-generative model (predict next frame's pixels, e.g. a small decoder / ConvLSTM) | Rejected as *the model* — that is the anti-JEPA bet (the Genie-style approach). Kept, in a simple copy-last-frame form, as the **baseline** the JEPA must beat. |
| 12 | Recurrent world model (LSTM over embeddings) | Deferred. A one-step predictor is the cleanest test of the core claim; multi-step planning is on the roadmap. |

## Evaluation design

| # | Approach | Verdict |
|---|----------|---------|
| 13 | **Surprise scoring, threshold-free AUC + accuracy at a validation-chosen threshold** | **WINNER.** Surprise = prediction error; impossible events should surprise a model that only ever saw possible physics. AUC needs no threshold; the accuracy threshold is chosen on a *separate validation split* so the test set is never tuned on. A supervised "impossible classifier" was rejected outright: training on the impossible types would leak the test and inflate the numbers. |

## What the winner costs us (honest trade-offs)

- A synthetic ball world is not the physical world. Good numbers here prove
  the *mechanism* (embedding prediction learns physics expectations), not
  real-world competence. The REPORT says this plainly.
- A CNN encoder can cheat slightly by encoding near-pixel detail in its
  embedding. The embedding is only 64-d for a 1024-pixel frame, so the
  bottleneck is real, but v2 should probe what the embedding actually holds.
