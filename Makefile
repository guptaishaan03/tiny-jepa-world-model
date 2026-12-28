.PHONY: install test train evaluate all

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -q

train:
	python -m src.train

evaluate:
	python -m src.evaluate

all: train evaluate
