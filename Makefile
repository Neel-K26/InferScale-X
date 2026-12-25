# Everything here runs on CPU and downloads no model weights.
PY ?= .venv/bin/python

.PHONY: install test lint check guide

install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
	.venv/bin/pip install -e . --no-deps

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

check: lint test

# Regenerate the study-guide files from the lesson source (a test fails if they are stale).
guide:
	$(PY) -m scripts.guide.build
