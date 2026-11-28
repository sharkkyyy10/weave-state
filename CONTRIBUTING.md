# Contributing

1. Install everything once: `bash scripts/setup.sh` (needs Node 22+, Python 3.11+, git, curl).
2. Activate the hooks: `git config core.hooksPath scripts/hooks`.
3. Make a small, focused change with tests. Python code is typed (`mypy --strict` on `src/`),
   formatted and linted with ruff; the site uses Biome, Vitest and Playwright.
4. Run the quality gate before every commit: `bash scripts/check.sh`. It must end with
   "all checks passed".
5. If you change the experiment, rerun `python experiments/tiny/run.py`, then
   `python scripts/readme_numbers.py` and `python scripts/walkthrough.py`, and commit the
   updated result files. Numbers in the README and on the site only ever come from those files.
6. Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `perf:`, `chore:`, `ci:`).
