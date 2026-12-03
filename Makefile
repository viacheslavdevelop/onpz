PYTHON ?= .venv/bin/python

.PHONY: install ingest check test lint format eval api ui up

install:
	$(PYTHON) -m pip install -e ".[dev]"

ingest:
	$(PYTHON) -m onpz_rag.cli ingest

check:
	$(PYTHON) -m onpz_rag.cli check

test:
	HF_HUB_OFFLINE=1 $(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m ruff check src tests

format:
	$(PYTHON) -m ruff format src tests

eval:
	HF_HUB_OFFLINE=1 $(PYTHON) -m onpz_rag.cli eval

api:
	$(PYTHON) -m onpz_rag.cli api

ui:
	$(PYTHON) -m onpz_rag.cli ui

up:
	$(PYTHON) -m onpz_rag.cli up
