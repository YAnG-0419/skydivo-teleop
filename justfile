[private]
default:
    @just --list

[group('env'), doc('Sync uv virtual environment and lockfile')]
sync:
    uv sync

[group('quality'), doc('Format Python files with ruff')]
format:
    uv run --frozen ruff format --config ruff.toml .

[group('quality'), doc('Check Python formatting with ruff')]
format-check:
    uv run --frozen ruff format --config ruff.toml --check .

[group('quality'), doc('Lint Python files with ruff')]
lint:
    uv run --frozen ruff check --config ruff.toml .

[group('quality'), doc('Check architecture boundaries and docs via plumb')]
arch-check:
    uv run --frozen plumb check --audit-rules

[group('test'), positional-arguments, doc('Run pytest unit and contract tests')]
test *args:
    uv run --frozen pytest "$@"

[group('quality'), doc('Run all static quality gates and tests')]
check: format-check lint arch-check test
