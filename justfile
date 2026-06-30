# List all available recipes when `just` is run with no arguments.
default:
    @just --list


################# PACKAGE MANAGEMENT #################

# Add one or more runtime dependencies and refresh requirements.txt.
add +packages:
    uv add {{packages}}
    uv export --no-hashes -o requirements.txt

# Remove one or more dependencies and refresh requirements.txt.
remove +packages:
    uv remove {{packages}}
    uv export --no-hashes -o requirements.txt

# Add one or more dev-only dependencies (ruff, pytest, etc.) to the `dev` group.
add-dev +packages:
    uv add --dev {{packages}}

# Install / refresh the local virtualenv from uv.lock (includes dev group).
sync:
    uv sync

# Re-resolve and upgrade uv.lock to the latest allowed versions.
lock:
    uv lock --upgrade

# Re-export requirements.txt from the current lockfile.
export-requirements:
    uv export --no-hashes -o requirements.txt

# Show outdated dependencies.
outdated:
    uv pip list --outdated


################# TESTING #################

# Run the full test suite. Extra args are forwarded to pytest, e.g. `just test -k qft`.
test *args:
    uv run pytest {{args}}

# Run tests with coverage reporting (terminal + xml for CI upload).
test-cov:
    uv run pytest --cov=src --cov-report=term-missing --cov-report=xml

# Fail-fast iteration loop: stop on first failure, re-run last failures first.
test-fast:
    uv run pytest -x --ff


################# LINT / FORMAT #################

# Auto-format the codebase with ruff.
fmt:
    uv run ruff format .

# Verify formatting without modifying files (used in CI).
fmt-check:
    uv run ruff format --check .

# Lint the codebase with ruff.
lint:
    uv run ruff check .

# Lint and auto-fix what ruff can fix.
lint-fix:
    uv run ruff check --fix .

# Composite check: format, lint, and test. Mirrors what CI runs.
check: fmt-check lint test


################# NOTEBOOKS #################

# Launch JupyterLab pointing at the notebooks directory.
nb:
    uv run jupyter lab notebooks/

# Strip outputs from all notebooks for cleaner diffs.
nb-clean:
    uv run --with nbstripout nbstripout notebooks/*.ipynb


################# HOUSEKEEPING #################

# Remove caches, build artifacts, and coverage reports.
clean:
    rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info coverage.xml .coverage htmlcov
    find . -type d -name __pycache__ -prune -exec rm -rf {} +

# Nuke the virtualenv (next `just sync` rebuilds it from scratch).
clean-venv:
    rm -rf .venv


################# CI #################

# Reproducible install used by CI: fails if uv.lock is out of sync with pyproject.toml.
ci-install:
    uv sync --frozen

# Full CI pipeline: install pinned deps, then run all quality gates.
ci: ci-install fmt-check lint test-cov
