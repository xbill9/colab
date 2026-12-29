#!/usr/bin/env bash
# Sign in to Colab, then request a v5e-1 TPU and run the drafters notebook on it.
# Usage: ./v5e1.sh [attempts]      (default 10)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

echo "Step 1: Colab sign-in (skipped if the login is still good)"
colab --auth oauth2 sessions

echo "Step 2: requesting a v5e-1, up to ${1:-10} tries. Keep this terminal open."
python3 -u tools/verify_on_tpu.py --auth oauth2 --attempts "${1:-10}" \
    llamacpp_tpu_drafters_qat_e2b_v5e1 2>&1 | tee v5e1.log
