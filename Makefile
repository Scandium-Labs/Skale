.PHONY: install test lint format examples verify clean

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

test-numerical:
	python -m pytest tests/numerical

lint:
	python -m ruff check src tests

format:
	python -m ruff format src tests

examples:
	python scripts/run_examples.py

verify:
	python scripts/verify_installation.py

clean:
	rm -rf build dist .pytest_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
