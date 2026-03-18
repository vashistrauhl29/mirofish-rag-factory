.PHONY: install lint format test test-unit test-integration coverage security-scan harvest clean

PYTHON := python
SRC    := src
TESTS  := tests
CONFIG := config/sources.yaml
OUTPUT := output/

# ── Setup ────────────────────────────────────────────────────────────────────

install:
	$(PYTHON) -m pip install -e ".[dev]"

# ── Code Quality ─────────────────────────────────────────────────────────────

format:
	$(PYTHON) -m black $(SRC) $(TESTS)
	$(PYTHON) -m isort $(SRC) $(TESTS)

lint:
	$(PYTHON) -m ruff check $(SRC) $(TESTS)
	$(PYTHON) -m black --check $(SRC) $(TESTS)
	$(PYTHON) -m isort --check-only $(SRC) $(TESTS)

# ── Security ─────────────────────────────────────────────────────────────────

security-scan:
	$(PYTHON) -m bandit -r $(SRC) -c pyproject.toml

# ── Tests ─────────────────────────────────────────────────────────────────────

test:
	$(PYTHON) -m pytest $(TESTS)

test-unit:
	$(PYTHON) -m pytest $(TESTS) -m unit

test-integration:
	$(PYTHON) -m pytest $(TESTS) -m integration

coverage:
	$(PYTHON) -m pytest $(TESTS) --cov=$(SRC)/harvester --cov-report=term-missing --cov-report=html

# ── Pipeline ──────────────────────────────────────────────────────────────────

harvest:
	$(PYTHON) -m harvester.cli harvest --config $(CONFIG) --output $(OUTPUT)

harvest-dry:
	$(PYTHON) -m harvester.cli harvest --config $(CONFIG) --output $(OUTPUT) --dry-run

# ── Cleanup ───────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .coverage htmlcov/ .pytest_cache/ .ruff_cache/ dist/ build/
