# Developer shortcuts. The lint + test gate a code-quality check runs:
#   make check
PY ?= .venv/bin/python

.PHONY: lint test check fmt

lint:          ## Ruff: correctness rules (see pyproject.toml)
	$(PY) -m ruff check .

fmt:           ## Apply the safe autofixes
	$(PY) -m ruff check . --fix

test:          ## The free, offline test suite (no API calls)
	$(PY) -m pytest tests/

check: lint test  ## What the gate runs

# The paid model eval is deliberately not part of `check`:
#   $(PY) test_validation_model.py
