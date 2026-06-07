#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export OGA_RUNS="${OGA_RUNS:-50}"
export RUN_CUSTOM_PROMPTS="${RUN_CUSTOM_PROMPTS:-1}"
export RUN_B32="${RUN_B32:-0}"

bash scripts/reproduce.sh
