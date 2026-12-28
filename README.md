# tiny-jepa-world-model

**The 30-second version, busboy-simple.**

A waiter (an LLM) can memorise the whole menu and talk beautifully about food
he has never seen cook. A cat sitting in the kitchen can't talk at all — but
it has watched ten thousand glasses and it *knows* which ones are about to
fall. Yann LeCun's bet is that real intelligence is the cat.

**JEPA** is the cat, as a learning rule: don't predict every pixel of what
happens next. Predict a short *summary* of what happens next. This repo builds
the smallest honest version of that idea — a tiny JEPA-style world model that
watches a ball bounce under gravity, learns to predict the next summary
(embedding), and is then tested on the question from the reel that started
this project: **can it spot events that are physically impossible?**

## What it proves, and what it does not

It proves the *mechanism*: a model trained **only on possible physics**, with
a loss that never touches pixels, learns expectations strong enough to flag
most impossible events it has never seen — far better than a pixel baseline
and far better than the same model untrained (numbers below).

It does **not** prove anything about real video, robots, or human-level AI.
The world here is one ball in a 32×32 box. See [REPORT.md](REPORT.md) for the
full honest write-up, and [docs/RESEARCH.md](docs/RESEARCH.md) for the
13 approaches considered before building this one.

## Results (held-out test set, measured — method in REPORT.md)

Test: 128 possible + 128 impossible sequences (32 per impossible type),
never trained on, thresholds chosen on a separate validation split only.

| Model | AUC | Accuracy | Impossible detected | False alarms on possible |
|---|---|---|---|---|
| **Trained JEPA (mean surprise)** | **0.893** | 0.789 | 0.664 | 0.086 |
| Trained JEPA (max surprise, secondary) | 0.915 | 0.855 | 0.742 | 0.031 |
| Untrained JEPA (same architecture, random weights) | 0.467 | 0.488 | 0.250 | 0.273 |
| Pixel baseline (copy-last-frame, pixel error) | 0.457 | 0.527 | 0.078 | 0.023 |

Per type (mean surprise): pass-through-wall **1.00**, vanish **0.97**,
teleport **0.47**, mid-air reversal **0.22**. The model is strong where an
impossible event changes what happens *next* for several frames, and weak on
reversal — a reversed trajectory is, step by step, almost legal physics
again. Full analysis in [REPORT.md](REPORT.md).

Training: 195,968 parameters, 512 training sequences, 30 epochs,
**68.7 s on CPU** (4 vCPUs). Prediction loss 0.634 → 0.175.

## Quickstart

```bash
pip install -r requirements.txt   # CPU-only PyTorch, numpy, pytest
make test                         # 19 tests
make train                        # ~70 s on CPU -> artifacts/model.pt
make evaluate                     # -> artifacts/results.json + table above
```

Or step by step: `python -m src.train`, then `python -m src.evaluate`.
All seeds are fixed; the run reproduces.

## How it works

```
frame ──[CNN encoder]──► embedding (64 numbers: the summary)
embedding_t ──[MLP predictor]──► predicted embedding_{t+1}
loss = distance(predicted, actual next embedding)     ← never pixels
```

- **The world** (`src/data.py`): a ball under gravity in a box, rendered as
  16-frame 32×32 grayscale clips. Impossible clips break exactly one rule:
  teleport, vanish/reappear, pass-through-floor (wraps in from the top), or
  mid-air direction reversal.
- **Anti-collapse guard** (`src/model.py`): if every frame mapped to the same
  embedding, prediction error would be 0 and the model would know nothing.
  Two guards: a stop-gradient on the target embedding, and a VICReg-style
  variance hinge forcing each embedding dimension to stay spread out. A final
  LayerNorm pins the embedding scale — without it, an early run's prediction
  loss *exploded* from 0.007 to 22.1 as embeddings grew to satisfy the
  variance term. That failure and its fix are documented in REPORT.md.
- **Surprise = detection**: a sequence's surprise is its embedding prediction
  error. The model only ever trained on possible physics, so impossible
  events should surprise it. No impossible example is ever trained on — a
  supervised "impossible classifier" would leak the test.
- **Metrics** (`src/metrics.py`): AUC implemented from scratch
  (Mann–Whitney), no sklearn dependency.

## Layout

```
src/data.py       physics simulator + possible/impossible generators
src/model.py      JEPA encoder/predictor, loss, pixel baseline
src/metrics.py    AUC / threshold / accuracy
src/train.py      train on possible sequences only
src/evaluate.py   validation-thresholded held-out evaluation
tests/            physics sanity, model shapes, metric correctness
docs/RESEARCH.md  approaches considered and why this one won
REPORT.md         the full report: method, results, weaknesses, roadmap
```

## License

MIT — see [LICENSE](LICENSE).
