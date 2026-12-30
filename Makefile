PYTHON ?= python3
TRAIN_PYTHON ?= finetune/.venv/bin/python
export TMPDIR := $(CURDIR)/build/tmp
export HF_HOME ?= $(CURDIR)/.cache/huggingface

.PHONY: test test-training report lint
test:
	mkdir -p "$(TMPDIR)"
	$(PYTHON) -m unittest discover -s tests -v

test-training:
	mkdir -p "$(TMPDIR)"
	$(TRAIN_PYTHON) -m unittest discover -s tests/training -v

report:
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
	cp report/build/main.pdf report/main.pdf

lint:
	ruff check --config pyproject.toml .
	ruff format --config pyproject.toml --check .
