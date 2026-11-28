.PHONY: install test lint all serve

install:
	pip install -e ".[serve,dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts && ruff format --check src tests scripts

all:
	./scripts/run_all.sh

serve:
	python scripts/serve.py
