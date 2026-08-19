#!/bin/bash
set -uo pipefail

# Fail-closed: any crash below leaves a 0 reward.
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt

# Install the oce_bench grader (deps already present in the image).
pip install --no-cache-dir --no-deps /tests/oce_bench-*.whl

# Score the agent's decision against the recertified acceptable set.
python /tests/verify.py
