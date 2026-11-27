#!/usr/bin/env bash
# Install every dependency needed by scripts/check.sh. Idempotent; used locally and in CI.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
die() { printf '\033[1;31m✖\033[0m %s\n' "$*" >&2; exit 1; }
node -e 'process.exit(Number(process.versions.node.split(".")[0]) >= 22 ? 0 : 1)' || die "Node >= 22 required"
command -v python3 >/dev/null || die "python3 required"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || die "Python >= 3.11 required"
[[ -d .venv ]] || python3 -m venv .venv
.venv/bin/python -m pip install --upgrade --quiet pip
.venv/bin/python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --quiet -e ".[dev]"
(cd site && npm ci)
if [[ "${CI:-}" == "true" ]]; then
  (cd site && npx playwright install --with-deps chromium)
else
  (cd site && npx playwright install chromium)
fi
echo "setup complete"
