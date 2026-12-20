# Contributing to Greeny

Thank you for helping make **Greeny** better for Linux users everywhere!

## Development Setup

```bash
git clone https://github.com/m7hanan/greeny.git
cd greeny
./install.sh
```

## Running Tests & Syntax Checks

All unit tests are headless (no X11 display or GPU required):

```bash
.venv/bin/python -m py_compile *.py
.venv/bin/python -m pytest -v
```

## Pull Request Guidelines

1. Keep changes focused and well-tested (add unit tests in `tests/` for new grammar rules, safety checks, or router logic).
2. Never commit personal paths, local configs (`config.json`), logs, screenshots, or credentials.
3. Preserve Greeny's core safety invariants:
   - Exact `STOP` must always interrupt immediately (even in Wake-Word mode).
   - Negations (`"don't click"`, `"click pannaadha"`) must cancel provisional targets without clicking.
   - Destructive shell commands must remain guarded by confirmation.
4. Ensure `pytest` and `py_compile` pass cleanly before opening a PR.
