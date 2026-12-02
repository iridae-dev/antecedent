#!/usr/bin/env bash
# Verification records. A development machine earns them; CI only checks.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
exec python3 assurance/verification/verification_records.py "$@"
