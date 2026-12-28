.PHONY: install test train evaluate all train-v2 evaluate-v2 all-v2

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

all: train evaluate

all-v2: train-v2 evaluate-v2
