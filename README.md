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

## Results — v2: two-frame (velocity-aware) context

v1's blind spot was diagnosed in the v1 report: a single frame shows where
the ball *is*, not where it is *going*, so a mid-air reversal is in
principle invisible to a one-frame predictor. **v2 changes exactly one
thing**: the predictor now receives the last **two** embeddings,
`[z_{t-1}, z_t]`, so velocity is the difference it can compute. Same world,
same splits and seeds, same metric definitions, same training recipe.
Reversal detection went **0.22 → 0.91** — and the fix lifted everything:

| Model (v2) | AUC | Accuracy | Impossible detected | False alarms |
|---|---|---|---|---|
| **Trained JEPA v2 (mean surprise)** | **0.986** | 0.949 | 0.922 | 0.023 |
| Trained JEPA v2 (max surprise, secondary) | 0.997 | 0.957 | 0.914 | 0.000 |
| Untrained JEPA v2 (random weights) | 0.515 | 0.512 | 0.688 | 0.664 |
| Pixel baseline (unchanged) | 0.457 | 0.527 | 0.078 | 0.023 |

Per type, v1 → v2 (mean surprise): reversal **0.22 → 0.91**, teleport
**0.47 → 0.78**, vanish **0.97 → 1.00**, pass-through **1.00 → 1.00**.

**What it could see before vs what it can see now (direction is the change):**

|  | What the predictor is shown | What it can therefore know | What it cannot know |
|---|---|---|---|
| **v1 (before direction)** | One frame only: a single still summary, z_t | Where the ball *is* in that instant (position) | Which way the ball is moving, or how fast. Direction and speed are simply not in a single still frame. |
| **v2 (with direction)** | Two frames in a row: [z_{t-1}, z_t] | Where the ball is **and** which direction it is moving and roughly how fast, because direction = the change from the first frame to the second | Nothing new is hidden here: if direction does not change, the next step is predictable; if it does, that change is now visible. |

That is why the new case works: a **mid-air reversal** is a direction
change with no wall to explain it. In v1 the ball's position after a
reversal still looked normal, and the model had never been shown the
direction that was reversed, so it mostly missed the event (0.22). In v2
the model *is* shown the direction the ball was travelling in, so when
the next frame goes the opposite way, its prediction is wrong in a big,
measurable way and the surprise score spikes — which is how the
reversal is now detected (0.91).
(The untrained v2's high "detection" is meaningless — its false-alarm rate
is 0.664 and its AUC is at chance, 0.515.) v2 has 204,160 parameters
(+8,192: one wider predictor layer) and trained in **61.2 s on CPU**.
Full v2 method, caveats and the context-options research are in
[REPORT.md](REPORT.md) §8 and [docs/RESEARCH.md](docs/RESEARCH.md).
Committed result files: `results/v1_results.json`, `results/v2_results.json`.

## Results — v3: how far ahead can it imagine? (multi-step rollout)

v2 learned to guess the **next second**. v3 asks: can it imagine a whole
chain of seconds? **Rollout** means the model predicts the next summary,
then feeds *its own guess* back in as if it were real, again and again —
it never peeks at the true future frames. One-step prediction is guessing
the next second; rollout is imagining a whole chain of seconds using only
your own guesses, so **small errors pile up — that piling-up is called
drift**. v3 is evaluation only (no new training): the v2 model, rolled
out 1, 2, 4 and 8 steps, on the same held-out clips as v1/v2.

**Drift — prediction error on normal clips (lower = imagining well):**

| Steps ahead | Rollout error | Teacher-forced error* | Untrained rollout |
|---|---|---|---|
| 1 | 0.021 | 0.021 | 0.984 |
| 2 | 0.062 | 0.020 | 0.986 |
| 4 | 0.259 | 0.020 | 0.992 |
| 8 | **0.922** | 0.022 | 0.992 |

\*Teacher-forced = predicting the same frames one step at a time from the
TRUE previous frames (the v2 setting). It stays flat at ~0.02, so the
model's one-step physics is fine at every distance — the rollout blow-up
is purely its own small errors compounding, ~44× by 8 steps.

**Can rollout error still spot impossible events?** Scored on the same
target frames (12–14) at every horizon, so only the distance changes:

| Steps ahead | AUC | Impossible detected | False alarms | Untrained AUC |
|---|---|---|---|---|
| 1 | 0.820 | 0.703 | 0.188 | 0.566 |
| 2 | 0.890 | 0.750 | 0.070 | 0.500 |
| 4 | **0.948** | 0.859 | 0.086 | 0.415 |
| 8 | 0.730 | 0.797 | **0.555** | 0.413 |

The honest story: imagining a few steps ahead *helps* detection up to
4 steps (the impossible event's consequences accumulate in the real clip
while the rollout keeps following legal physics), then drift drowns the
signal — by 8 steps the model is nearly as surprised by normal clips as
by impossible ones, and the detector fires on 55% of normal clips. Its
useful imagination horizon in this world is about **4 steps**. Full
method, per-type numbers and caveats: [REPORT.md](REPORT.md) §9.
Committed results: `results/v3_results.json` (reproduce:
`make evaluate-v3`).

## Results — v4: practise with your eyes closed (rollout training)

v2/v3's trainee only ever practised with the teacher showing him the
real plate every second — then we asked him to imagine 8 seconds alone
and he drifted. **v4 is the same trainee, same kitchen, but now he
practises with his eyes closed for several seconds at a time**: during
training the predictor is unrolled on its *own* guesses for 8 steps and
penalised at every step (plus the ordinary one-step loss — the only
change is the training objective). Did it learn to stay on track?

**Partly — and the trade-off is the real result.** Drift on normal clips:

| Steps ahead | v2 model (v3) | v4 model | v4 teacher-forced |
|---|---|---|---|
| 1 | **0.021** | 0.075 | 0.075 |
| 2 | **0.062** | 0.156 | 0.071 |
| 4 | **0.259** | 0.292 | 0.069 |
| 8 | 0.922 | **0.509** | 0.080 |

The v4 model's errors compound far more slowly (×6.8 from step 1 to 8,
vs ×44 for the v2 model) and its 8-step error is nearly halved — but it
*starts* worse: its one-step predictions are less sharp (training
one-step loss 0.080 vs v2's 0.022), so it only pulls ahead at 8 steps.
Detection by horizon tells the same story: v4 is a little worse at
1–4 steps (AUC 0.794 / 0.858 / 0.922 vs 0.820 / 0.890 / 0.948) and
clearly better at 8 (0.823 vs 0.730, false alarms 0.258 vs 0.555).

And the cost shows up in the standard one-step test too: v4's full-clip
AUC is 0.966 (v2: 0.986) and — the sharpest cost — reversal detection
under the primary mean scorer fell **0.91 → 0.62** (the max scorer is
nearly intact: AUC 0.986, reversal 0.84). Rollout training bought a
steadier imagination and paid with some of the crisp one-step signal
that made v2 good. Neither model dominates; which you want depends on
whether the job is spotting the next second or imagining the next
eight. Full method, tables and caveats: [REPORT.md](REPORT.md) §10.
Committed results: `results/v4_results.json` (reproduce:
`make train-v4 && make evaluate-v4`).

## X-ray: what's actually written on the note's 64 lines?

Before trying to beat the v2/v4 trade-off by *trimming* the embedding
note, we X-rayed it (linear probes against the simulator's true
position/velocity, per-dimension rollout drift, and a direct
cut-the-lines ablation test; REPORT.md §11, reproduce: `make xray`).
Busboy version: the note has 64 lines. Which lines are the address,
which are the direction, which are blank?

- **No blank lines.** Every one of the 64 numbers is active (std
  ≈ 1) in both models — there are no junk lines waiting to be cut.
- **The address is on the note, clearly:** position reads out of a
  single frame's note at R² 0.98–1.00. **The direction is on the
  note too:** velocity reads out of the *difference* of two notes
  at R² 0.58–0.86. But both are written as chords, not single
  lines — spread over dozens of numbers in combination.
- **The lines that drift most are mostly not the physics lines**
  (importance-vs-drift correlation is *negative*, −0.64…−0.14) —
  but drift is a thin layer over *all* the lines, not a junk
  corner: the 10 worst lines hold only ~22% of the 8-step drift.
- **Cutting lines fails, even the "junk" ones:** ablating the 8
  least important numbers (no retraining) *doubled* 4-step drift
  (0.259 → 0.511) and cut reversal detection 0.91 → 0.75. The
  predictor reads combinations; a low-importance line is not an
  unused line.
- **Verdict:** trimming is not the way out. What the X-ray supports
  is a **split note** — separate lines for the sharp facts
  (position/direction, trained v2's way) and for the steady
  imagination (trained v4's way), so the two jobs stop fighting
  over the same 64 lines — with a gentle-dose rollout sweep as the
  cheap companion experiment.

## Results — v5: full chilli vs a pinch of chilli (gentle-dose sweep)

v4's rollout training was a full spoon of chilli: it steadied the
imagination but dulled the taste (reversal 0.91 → 0.62). **v5 tries
pinches instead** — four gentler doses of the same training,
pre-registered before any run (arms and the winning bar written down
in advance, REPORT.md §12), each scored on the same tests as v2–v4:

| Dose (steps, strength) | Sharpness (AUC / reversal) | 8-step drift | Error growth |
|---|---|---|---|
| None (v2) | 0.986 / 0.91 | 0.922 | ×44 |
| 4 steps, full strength | 0.983 / 0.91 | 0.861 | ×31 |
| 8 steps, 0.3 strength | 0.973 / 0.53 | 0.505 | ×11 |
| **4 steps, 0.3 strength** | **0.987 / 0.84** | **0.544** | ×21 |
| 8 steps, 0.1 strength | 0.982 / 0.75 | 0.639 | ×17 |
| 8 steps, full strength (v4) | 0.966 / 0.62 | 0.509 | ×6.8 |

**Verdict, honestly:** under the bar set in advance, *no dose beats
the trade-off* — so split-note is next, as the X-ray advised. But
the 4-step, 0.3-strength pinch came close: it matches v2's overall
score, keeps most of the sharpness, and cuts 8-step drift by 41% —
it missed the pre-set bar on one number only (error growth ×21.4
vs ×20 allowed), and we don't move bars after the race. Full
pre-registration, tables and caveats: [REPORT.md](REPORT.md) §12.
Committed results: `results/v5_sweep_results.json` (reproduce:
`make sweep-v5`).

## Results — v6: one note, two pages (split-note)

The X-ray's advice, built: the note's 64 lines are split into two
pages of 32 from the start. **The sharp page** only ever practises
one second ahead (v2's recipe — and the long-imagination training
mathematically *cannot* reach it: no gradient path exists, pinned
by a test). **The steady page** practises imagining ahead (the
gentle 4-step, 0.3-strength dose from v5). They no longer fight
because they no longer share lines. One shared encoder trunk,
two heads, two predictors; 220,800 parameters (v2: 204,160 — the
extra is predictor width, declared in advance).

| Exam | Headline | Bar (set in advance) |
|---|---|---|
| Sharp page, one-step | AUC **0.983**, reversal 0.81 | reversal ≥ 0.85 ✗ |
| Steady page, rollout | 8-step drift **0.532**, growth ×23.0 | drift ≤ 0.65 ✓, growth ≤ ×20 ✗ |
| Combined (one model) | AUC 0.981, reversal **0.88** | — |

**Verdict, honestly:** under the pre-registered rule, *v6 does not
beat the trade-off either* — both sides miss by a little (reversal
by 0.04, growth by ×3.0, the same low-first-step-error ratio trap
that caught v5's best arm). What the split did prove: each page
became a *complete* note on its own — in v2, half the note alone
reads the ball's sideways speed at R² 0.31; in v6, each page alone
reads it at 0.70+. And the combined model's reversal (0.88) is the
best of any rollout-trained model here. Full pre-registration,
tables, hypotheses and caveats: [REPORT.md](REPORT.md) §13.
Committed results: `results/v6_results.json` (reproduce:
`make all-v6`).

## Tidy-up: the exam, sat twice, on a longer paper

Every number above came from *one* training run and a test of 32
clips per trick — like judging a trainee on one busy Friday with a
short exam. One lucky or unlucky day can fool you. So the three
contenders (v2, arm C, v6) sat the exam **again**: retrained with a
second seed on fresh training clips, and re-tested on a paper four
times longer (512 + 512 clips). The old checkpoints reproduced
their published numbers *exactly* through the new code path, so
the comparisons are clean. Two-seed headlines on the big test:

| Model | AUC | Reversal | 8-step drift |
|---|---|---|---|
| v2 | 0.991 [0.990, 0.991] | 0.80 [0.80, 0.81] | 0.83 [0.78, 0.88] |
| arm C | 0.986 [0.985, 0.987] | 0.78 [0.71, 0.85] | 0.53 [0.52, 0.53] |
| v6 (sharp / steady) | 0.987 [0.986, 0.987] | 0.80 [0.77, 0.84] | 0.48 [0.44, 0.52] |

What we learned: the drift story is **real** (rollout-trained
models imagine 8 steps ahead with about half of v2's error, in
every seed), and so is v6's sharp-reversal shortfall (below the
0.85 bar in both seeds). But v2's famous 0.91 reversal was partly
a short-exam fluke — on the long paper all three models read
reversals about equally (0.78–0.80), and arm C's growth-ratio
near-miss straddles its bar across seeds (×19.7 one seed, ×26.8
the other): that ratio was noise. Full plan, tables and verdicts:
[REPORT.md](REPORT.md) §15. Committed results:
`results/tidyup_results.json` (reproduce: `make tidyup`).

## Results — v7: black out the tape (masked prediction)

v1–v6 all learned by guessing the *next* second. Real V-JEPA 2
learns differently: the cook blacks out a few frames of the security
tape, and the trainee must write what the note for those frames
*should* say, from the frames he can still see. v7 tried exactly
that — same kitchen, same note, one block of 3–6 frames hidden per
clip — and sat two exams: spotting tricks by hiding one frame at a
time, and a **frozen-note exam** where a fresh standard reader
studies each model's frozen note (v7's vs v2's, same reader).

Straight answer: **it lost, on both exams.** Masked-surprise AUC
0.900 (the bar was 0.975; teleports especially slip through, because
frames on both sides let the model bridge the jump). And the
frozen-note exam: a reader on v7's note scores AUC 0.968 with 8-step
drift **2.09**, while the same reader on v2's note scores 0.999 with
drift **0.41**. The note still *contains* the physics — probes read
position at R² 0.99 — but it isn't built for walking forward:
guessing from your own guesses wanders off it. Filling gaps from
both sides and predicting the future turn out to be different
skills, and this project's exams reward the second. Full
pre-registration, tables and verdict: [REPORT.md](REPORT.md) §16.
Committed results: `results/v7_results.json` (reproduce:
`make all-v7`).

## Results — v8: give the trainee a hand (act and plan)

Until now the trainee only watched. v8 gives him a hand: every
second he can **nudge the ball** — left, right, up, down — or leave
it alone. The predictor now sees the nudge as well as the last two
notes, and learns on shifts where the nudges come at random. Then
the real exam: we name a target square, he imagines 256 nudge-plans
in his head, picks the one whose imagined ending lands closest to
the target, and carries it out for real.

Straight answer: **the hand works; the imagination isn't good
enough yet.** Knowing the nudge cuts his next-second error on
pushed steps by 38% versus an identical model that can't see the
nudge (0.161 vs 0.261) — the action channel is real. But his
one-step error is 0.154 overall, five times the passive world's
~0.02: the pushed world is simply harder to predict. And planning
exposes it — over 128 episodes he lands in the target square
**19 times (14.8%)**, versus 10 for random nudging and **128 out
of 128** for a cheat who plans with the real physics. The search
is fine and every target was reachable; the imagined futures are
wrong by ~12 px after 10 steps of guessing from his own guesses.
A steadier variant (rollout-trained) does a little better
everywhere — 21/128 — and changes no verdict. Full
pre-registration, tables and verdict: [REPORT.md](REPORT.md) §17.
Committed results: `results/v8_results.json` (reproduce:
`make all-v8`).

## Results — v9: practise the whole recipe (planning-grade training)

v8's trainee practised single nudges and failed an exam that
asked for whole ten-nudge recipes. So v9 practises the way he
will be tested: imagine the entire recipe from his own guesses,
graded at every imagined step (a K=10 rollout loss at full
weight — the main course, not v8-steady's pinch).

Straight answer: **it doesn't beat the pinch.** His one-step
error gets *worse* (0.220 vs v8's 0.154 — the heavy practice
coarsens the note every imagination starts from), his drift
curve flattens but stays above v8-steady's at every horizon
(h8: 1.189 vs steady's 1.060, v8's 1.325), and open-loop
planning lands on **exactly v8's count: 19/128** — closer misses
(9.5 px average vs 10.7), same score at the threshold. Both
pre-registered bars fail again, unmoved. The dose lesson from
v5 replicates in the action world: no dose and full dose both
lose to a pinch.

One secondary exam is new: a **second cook who tastes and
re-seasons after every step** (MPC — re-plan from the real
frames after each nudge). He rescues a lot: v9 jumps to 41/128
and v8-steady to **65/128**. But the ranking doesn't change —
the better imaginer is still the better cook's model — and
that contract (peeking at the real tray ten times) is not the
one the bars grade. Full pre-registration, tables and verdict:
[REPORT.md](REPORT.md) §18. Committed results:
`results/v9_results.json` (reproduce: `make all-v9`).

## Results — v10: scale the gentle dose (a bigger kitchen, a bigger notebook)

Same cook, same gentle recipe (v8-steady's pinch of rollout
practice) — but four times the practice services (2,048 clips)
and a notebook twice as wide (128 lines instead of 64). The
exam, the targets and the bars do not move.

Straight answer: **scale helps everything — and it is not
enough.** One-step error falls 3.4× (0.038 vs v8-steady's
0.127; the note now reads position at R² 0.9998), drift at
8 steps improves to **0.823** (steady: 1.060) — the closest
any model has come to the 0.65 bar, still 27% above it — and
open-loop planning nearly doubles to **39/128**, clearing the
2×-random half of the planning bar (needs 20) but not the
half-of-oracle half (needs 64). Both bars fail, unmoved. The
failures that remain land just as far away as ever (~10.6 px):
scale converts borderline episodes, it does not rescue lost
ones, and the misses do not concentrate in push-heavy
episodes. The cost was ~3.5 extra training minutes.

The secondary exam is the headline: with the tasting cook
(MPC — re-plan after every real nudge), v10 reaches
**123/128**, near the oracle's 128. The scaled model's
short-horizon imagination plus feedback nearly saturates the
task; what still fails is ten steps of *blind* imagination.
Full pre-registration, tables and verdict: [REPORT.md](REPORT.md)
§19. Committed results: `results/v10_results.json` (reproduce:
`make all-v10`).

## Results — v11: scale once more (sixteen times the practice)

Same cook, same recipe, same bigger kitchen as v10 — the
rota is the only change: 8,192 practice services, sixteen
times the original kitchen's 512. The question was whether
the returns had run out. §20.1 declared the expectation
before training: they would shrink again.

Straight answer: **the scale road has run out.** One-step
error improves again (0.027 vs v10's 0.038) and drift at
8 steps improves again to **0.767** — the closest yet to
the 0.65 bar, still 18% above it — but open-loop planning
does not move: **38/128**, one *fewer* than v10's 39,
against the bar's 64. Both bars fail, unmoved. The failures
land closer than ever (mean 8.4 px vs v10's 10.6) — the
journeys end nearer the target; the same number end inside
the box. The three-point scaling curve is the section's
deliverable: the first 4× of data bought drift −0.237 and
+18 planning successes for +210 s of training; the second
4× bought drift −0.057 and −1 successes for +584 s. The
price of a unit of drift rose ~12× in one step. With the
tasting cook (MPC), v11 reaches **125/128** (v10: 123) —
the practical system was already saturated. What limits
blind ten-step imagination here is not a data shortage
anymore; it is the compounding itself. Full
pre-registration, the curve and the verdict: [REPORT.md](REPORT.md)
§20. Committed results: `results/v11_results.json`
(reproduce: `make all-v11`).

## Results — v12: three cooks judge the toss (the committee)

One cook imagining where the ball lands is a guess.
v12 puts three cooks on it — the v10 model plus two
fresh trainings of the identical recipe at different
seeds — and lets a committee planner judge every
candidate toss. The members' private notes can't be
mixed (different shorthand), so each cook calls out a
*landing spot*, and only the spots are combined: score
= average distance to the target + a penalty (λ = 1.0,
fixed in advance) for futures the three cooks *disagree*
about. The question: does distrusting shaky futures
plan better — and does it stop the planner spoiling
the 8 episodes plain physics already solves?

Straight answer: **the committee works; the distrust
doesn't.** The committee scores **49/128** — the best
open-loop planning of the project (v10: 39, v11: 38) —
with endings much closer (mean 5.4 px vs v10's 8.3).
But the λ = 0 control, which just averages the three
landing spots with no distrust at all, scores 48: plain
ensembling is worth +9, the disagreement penalty +1,
a coin flip. Its own diagnostic is flat — chosen
futures the committee *failed* on show the same
agreement (2.00 px) as the ones it won (2.01 px) — and
it spoils 6 of the 8 free episodes, worse than v10's
5. The three cooks were raised on identical data, so
they share their blind spots: where their education is
wrong, all three are wrong together, and there is no
disagreement for a penalty to read. The standing bar
(≥64/128) still fails, unmoved. Full pre-registration,
controls and verdict: [REPORT.md](REPORT.md)
§21. Committed results: `results/v12_results.json`
(reproduce: `make all-v12`).

## Results — v13: three kitchens (the data-diverse committee)

v12's cooks were triplets: same recipe, identical
training data, different shuffles — so they shared
their blind spots and their disagreement said nothing.
v13 keeps everything else and changes only the
schooling: the v10 model plus two fresh trainings of
the identical recipe, one on a base-35000 stream of
practice clips, one on base-36000 — three cooks from
three different kitchens. Same committee planner, same
distrust penalty (λ = 1.0, carried over unretuned).

Straight answer: **the diverse committee is the best
planner of the project — 57/128** (v12: 49, v10: 39),
its members are individually steadier (solo spread 3
successes, vs the triplets' 10), and it nearly stops
spoiling the free episodes: only **2 of 8** episodes
plain physics already solves, where v12 spoiled 6 and
v10 spoiled 5. The disagreement signal also woke up:
chosen futures that fail now carry visibly more
disagreement than ones that succeed (+0.38 px gap,
where v12's was flat at −0.01). But the reading was
written down before training — "informative" needs a
gap of 0.5 px — and 0.38 is below it, so the
registered verdict stands: **still not informative**,
and the standing planning bar still fails (57 < 64,
the closest yet). Per the pre-registration, that
closes the disagreement line at this scale — with the
diverse committee kept as the best planner the
project has. Full pre-registration, controls and
verdict: [REPORT.md](REPORT.md)
§22. Committed results: `results/v13_results.json`
(reproduce: `make all-v13`).

## Quickstart

```bash
pip install -r requirements.txt   # CPU-only PyTorch, numpy, pytest
make test                         # 70 tests
make train                        # v1: ~70 s on CPU -> artifacts/model.pt
make evaluate                     # v1: -> artifacts/results.json
make train-v2                     # v2: -> artifacts/v2/model.pt
make evaluate-v2                  # v2: -> artifacts/v2/results.json
make evaluate-v3                  # v3 rollout on the v2 model -> results/v3_results.json
make train-v4                     # v4: rollout training -> artifacts/v4/
make evaluate-v4                  # v4 rollout + one-step eval -> results/v4_results.json
make xray                         # embedding X-ray (probes/drift/ablation) -> results/xray_results.json
make sweep-v5                     # v5 gentle-dose sweep (trains arms A-D) -> results/v5_sweep_results.json
make all-v6                       # v6 split-note: train + evaluate -> results/v6_results.json
make tidyup                       # S15 robustness study: seed-1 retrains + big test -> results/tidyup_results.json
make all-v7                       # v7 masked prediction: train + both exams -> results/v7_results.json
```

Or step by step: `python -m src.train`, then `python -m src.evaluate`
(add `--context 2 --out-dir artifacts/v2` / `--model-path ...` for v2).
All seeds are fixed; both versions reproduce — v1 was re-run after the v2
refactor and matched its published numbers exactly.

## How it works

```
frame ──[CNN encoder]──► embedding (64 numbers: the summary)
v1: embedding_t ──[MLP predictor]──► predicted embedding_{t+1}
v2: [embedding_{t-1}, embedding_t] ──[MLP predictor]──► predicted embedding_{t+1}
loss = distance(predicted, actual next embedding)     ← never pixels
```

In v2 the predictor sees two consecutive summaries, so it can compute the
ball's velocity (the difference) instead of guessing direction from a
still photo. That is the entire v2 change; the `--context` flag selects it
(`JEPA(context=1)` is v1, `JEPA(context=2)` is v2).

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
src/evaluate_rollout.py  v3 multi-step rollout evaluation (drift + detection)
src/evaluate_v4.py       v4 evaluation: v3 rollout protocols + v2 one-step protocol
src/xray.py              embedding X-ray: linear probes, per-dim drift, ablation
src/sweep_v5.py          v5 gentle-dose sweep: pre-registered arms, decision rule
src/evaluate_v6.py       v6 split-note evaluation: sharp / steady / combined exams, per-half probes
src/tidyup.py            S15 robustness study: second seeds, big test set, bar reporting
src/masked.py            v7 masked prediction: mask sampler, transformer sequence model, frozen-note reader
src/train_v7.py          v7 training (masked task, v2 protocol otherwise)
src/evaluate_v7.py       v7 exams: (a) masked-surprise, (b) frozen-note vs the v2 control
tests/            physics sanity, model shapes, metric correctness
docs/RESEARCH.md  approaches considered and why this one won
REPORT.md         the full report: method, results, weaknesses, roadmap
```

## License

MIT — see [LICENSE](LICENSE).
