#!/bin/bash
# Held-out evaluation.  Runs with no arguments and scores every method on disk.
#
# A method is registered by outputs/<name>/adapter.json, e.g.
#   {"module": "method.oga_adapter", "factory": "make_adapter", "kwargs": {}}
# The evaluator (eval/test/) runs each registered adapter itself on the held-out
# EuroSAT split, one batch at a time, computes every metric from the returned
# class indices, and writes scoring/scores_test.json (old file deleted first;
# failed or missing runs get the worst value in every metric).

set -e

cd /home/user

python -m eval.test.evaluate_otta_slice
