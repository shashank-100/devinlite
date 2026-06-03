.PHONY: install dev run test cov lint type eval bench clean

install:
	uv venv --python 3.12
	uv pip install -e ".[dev]"

run:
	uv run uvicorn forgeagent.api.app:app --reload --port 8080

test:
	uv run pytest

cov:
	uv run pytest --cov=forgeagent --cov-report=term-missing --cov-fail-under=80

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

type:
	uv run mypy src/forgeagent

eval:
	uv run python -m evaluation.harness

bench:
	uv run python benchmarks/context_compaction_bench.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml
	rm -rf workspaces runs
	find . -type d -name __pycache__ -exec rm -rf {} +
