#!/usr/bin/env bash
# E7: the 3 DR3 chains in sequence (resumable). W=3 collection workers.
cd "$(dirname "$0")/.."
for s in 0 1 2; do W=${W:-3} bash scripts/e7_train_chain.sh $s; done
