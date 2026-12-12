.PHONY: install test test-numerical test-ui ui lint typecheck security format check check-all docs quickstart examples verify scan-secrets links clean

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

test-numerical:
	python -m pytest tests/numerical

test-ui:
	python -m pytest tests/integration/test_app_pages.py

ui:
	streamlit run app/Home.py

lint:
	python -m ruff check .

typecheck:
	python -m mypy src

security:
	python -m bandit -q -r src app scripts -ll

format:
	python -m ruff format src tests examples scripts benchmarks app

check:
	python -m compileall -q src tests examples scripts
	python -m ruff check .
	python -m ruff format --check src tests examples scripts benchmarks app
	python -m mypy src
	python -m bandit -q -r src app scripts -ll
	python scripts/check_version.py
	python scripts/check_links.py
	python -m pytest
	python scripts/scan_secrets.py
	python scripts/verify_installation.py

check-all: check docs

docs:
	python -m mkdocs build --strict

quickstart:
	python examples/quickstart.py

examples:
	python scripts/run_examples.py

verify:
	python scripts/verify_installation.py

scan-secrets:
	python scripts/scan_secrets.py

links:
	python scripts/check_links.py

clean:
	rm -rf build dist .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
