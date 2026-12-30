.PHONY: install test train evaluate all train-v2 evaluate-v2 all-v2 evaluate-v3 train-v4 evaluate-v4 all-v4 xray sweep-v5 train-v6 evaluate-v6 all-v6 tidyup train-v8 evaluate-v8 all-v8 train-v9 evaluate-v9 all-v9 train-v10 evaluate-v10 all-v10 train-v11 evaluate-v11 all-v11 train-v12-members evaluate-v12 all-v12 train-v13-members evaluate-v13 all-v13

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -q

train:
	python -m src.train

evaluate:
	python -m src.evaluate

# v2: two-frame (velocity-aware) context. Artifacts go to artifacts/v2/
# so v1 (artifacts/, copied to artifacts/v1/) is never overwritten.
train-v2:
	python -m src.train --context 2 --out-dir artifacts/v2

evaluate-v2:
	python -m src.evaluate --context 2 --model-path artifacts/v2/model.pt --results-path artifacts/v2/results.json

# v3: multi-step rollout evaluation on the trained v2 model (no training).
# Writes results/v3_results.json.
evaluate-v3:
	python -m src.evaluate_rollout

# v4: v2 architecture trained with a K=8 rollout loss. Artifacts go to
# artifacts/v4/ so the v2 checkpoint is never overwritten.
train-v4:
	python -m src.train --context 2 --rollout-steps 8 --out-dir artifacts/v4

# v4 evaluation: v3 rollout protocols on the v4 model + v2 one-step
# protocol on the v4 model. Writes results/v4_results.json.
evaluate-v4:
	python -m src.evaluate_v4

# X-ray: embedding diagnostic (probes, per-dim drift, ablation) on the
# v2 and v4 checkpoints. No training. Writes results/xray_results.json
# and results/xray_per_dim.csv.
xray:
	python -m src.xray

# v5: gentle-dose sweep -- pre-registered arms A-D (rollout K/weight
# variations), each scored on the v2 one-step, v3 rollout and X-ray
# probe protocols. Writes results/v5_sweep_results.json; checkpoints
# under artifacts/v5/<arm>/.
sweep-v5:
	python -m src.sweep_v5

# v6: split-note -- 64-d embedding split into protected sharp/steady
# 32-d halves with separate predictors; sharp half one-step only,
# steady half one-step + arm-C rollout dose (K=4, weight 0.3).
# Artifacts go to artifacts/v6/; evaluation writes
# results/v6_results.json (sharp / steady / combined exams + probes).
train-v6:
	python -m src.train --split --context 2 --rollout-steps 4 --rollout-weight 0.3 --out-dir artifacts/v6

evaluate-v6:
	python -m src.evaluate_v6

# S15 tidy-up: robustness study -- retrains v2 / arm C / v6 with
# training seed 1 (data base 11000) and evaluates all six
# checkpoints on a 4x bigger test set (base 23000, thresholds from
# the enlarged validation at base 22000). Writes
# results/tidyup_results.json; checkpoints under artifacts/tidyup/.
tidyup:
	python -m src.tidyup

all: train evaluate

# v7: see train-v7 / evaluate-v7 / all-v7 at the end of this file

all-v2: train-v2 evaluate-v2

all-v4: train-v4 evaluate-v4

all-v6: train-v6 evaluate-v6

# v7: masked prediction -- the real V-JEPA task. One contiguous block
# of 3-6 frames hidden per clip; predict the hidden frames' embeddings
# from the visible context (transformer sequence model). Evaluation
# runs exam (a) masked-surprise and exam (b) frozen-note (v7 vs the
# v2-encoder control) on the original and S15 big tests. Writes
# results/v7_results.json; checkpoints under artifacts/v7/.
train-v7:
	python -m src.train_v7

evaluate-v7:
	python -m src.evaluate_v7

all-v7: train-v7 evaluate-v7

# v8: action-conditioned JEPA + planning -- the interactive world
# (random-policy clips, base 31000), three pre-registered variants
# (conditioned / steady arm-C dose / blind control). Evaluation runs
# the prediction exam (base 33000) and the 128-episode planning
# exam (base 34000) vs random / no-op / oracle baselines. Writes
# results/v8_results.json; checkpoints under artifacts/v8/<variant>/.
train-v8:
	python -m src.train_v8 --variant conditioned
	python -m src.train_v8 --variant steady
	python -m src.train_v8 --variant blind

evaluate-v8:
	python -m src.evaluate_v8

all-v8: train-v8 evaluate-v8

# v9: planning-grade training -- v8's action-conditioned model with
# the loss changed to the planner's job (one-step + K=10 rollout at
# weight 1.0, gradient clipping on). Evaluation reruns the S17 exams
# (prediction, drift curves A/B, the same 128-episode open-loop
# planning exam through the S17 harness itself) plus the secondary
# closed-loop MPC exam for v9 and v8-steady. Writes
# results/v9_results.json; checkpoints under artifacts/v9/.
train-v9:
	python -m src.train_v9

evaluate-v9:
	python -m src.evaluate_v9

all-v9: train-v9 evaluate-v9

# v10: scale the gentle dose -- v8-steady's recipe exactly (one-step
# + arm-C rollout dose K=4, w=0.3, clip 1.0) with the S19.1 scale
# package: 2,048 train clips (base-31000 stream extended), embedding
# 128, 30 epochs / 960 steps. Evaluation reruns the S17/S18 exams
# (prediction, drift curves A/B, the same 128-episode open-loop
# planning exam through the S17 harness, with S17/S18 reproduction
# checks) plus the secondary MPC exam for v10 and v8-steady.
# Writes results/v10_results.json; checkpoints under artifacts/v10/.
train-v10:
	python -m src.train_v10

evaluate-v10:
	python -m src.evaluate_v10

all-v10: train-v10 evaluate-v10

# v11: scale once more -- v10's exact configuration (128-d,
# gentle dose K=4 w=0.3, clip 1.0) with the S20.1 intervention:
# data x4 again (8,192 train clips, base-31000 stream extended;
# first 2,048 bit-identical to v10's set), epochs adjusted
# 30 -> 20 (2,560 steps) per the pre-training timing probe.
# Evaluation reruns the S17/S18/S19 exams (prediction, drift
# curves A/B, the same 128-episode open-loop planning exam
# through the S17 harness, with S17/S18/S19 reproduction
# checks incl. v10) plus the secondary MPC exam and the
# three-point scaling curve. Writes results/v11_results.json;
# checkpoints under artifacts/v11/.
train-v11:
	python -m src.train_v11

evaluate-v11:
	python -m src.evaluate_v11

all-v11: train-v11 evaluate-v11

# v12: the committee -- an ensemble planner that distrusts
# shaky futures (S21.1). Member 0 IS the v10 checkpoint
# (artifacts/v10/model.pt), reused unmodified; members 1
# and 2 are v10's exact configuration at RNG seeds 1 and 2,
# trained on bit-identical data. The planner combines the
# members in POSITION space only (each member decoded by
# its own ridge probe): score = mean distance + lambda x
# cross-member disagreement, lambda = 1.0 pre-registered;
# lambda = 0 is the committee-mean control. Evaluation
# first reproduces S17-S20 through the shared harness,
# then runs the 128-episode committee exam plus the
# disagreement diagnostic. Writes results/v12_results.json;
# checkpoints under artifacts/v12/member<k>/.
train-v12-members:
	python -m src.train_v12 --member 1
	python -m src.train_v12 --member 2

evaluate-v12:
	python -m src.evaluate_v12

all-v12: train-v12-members evaluate-v12

# v13: the data-diverse committee (S22.1). Same committee,
# same planner, same lambda = 1.0 as v12 -- the ONLY change
# is the data: member 0 IS the v10 checkpoint (base-31000
# stream), member 1 trains on the base-35000 stream,
# member 2 on the base-36000 stream, each decoded by a
# probe fitted on its own stream. Evaluation first
# reproduces S17-S21 (incl. the v12 committee) through the
# shared harness, then runs the 128-episode committee exam
# plus the pre-registered hypothesis test (disagreement
# gap >= 0.5 px = informative). Writes
# results/v13_results.json; checkpoints under
# artifacts/v13/member<k>/.
train-v13-members:
	python -m src.train_v13 --member 1
	python -m src.train_v13 --member 2

evaluate-v13:
	python -m src.evaluate_v13

all-v13: train-v13-members evaluate-v13
