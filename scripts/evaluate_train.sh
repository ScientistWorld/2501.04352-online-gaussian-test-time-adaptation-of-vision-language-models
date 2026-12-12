#!/bin/bash
# Development (train-side) evaluation.  Runs with no arguments and scores every
# method registered under outputs/<name>/adapter.json on the development split,
# writing scoring/scores_train.json.  Same interface and checks as the held-out
# evaluation.  For quicker iterations: OTTA_STREAMS=<n> (first n of the 100
# stream orders) and OTTA_METHODS=a,b (only these registered methods).

set -e

cd /home/user

python -m eval.train.evaluate_otta_slice
