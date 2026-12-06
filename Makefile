.PHONY: install test test-numerical test-ui ui lint format check examples verify scan-secrets clean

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

format:
	python -m ruff format src tests examples scripts

check:
	python -m compileall -q src
	python -m ruff check .
	python -m ruff format --check src tests examples scripts
	python -m pytest
	python scripts/scan_secrets.py
	python scripts/verify_installation.py

quickstart:
	python examples/quickstart.py

examples:
	python scripts/run_examples.py

verify:
	python scripts/verify_installation.py

scan-secrets:
	python scripts/scan_secrets.py

clean:
	rm -rf build dist .pytest_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
