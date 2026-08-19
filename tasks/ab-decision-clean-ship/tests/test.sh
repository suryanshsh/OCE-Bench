#!/bin/bash
set -uo pipefail

# Default to a failing reward so any crash below scores 0 (fail-closed).
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt

# Install the oce_bench grader (deps already present in the image).
pip install --no-cache-dir --no-deps /tests/oce_bench-*.whl

# Score the agent's decision against the certified acceptable set.
python /tests/verify.py
