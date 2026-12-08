#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 BIO_CELLS=10000 BIO_THREADS=4 BIO_GABA_MS=0
mkdir -p replay
build() { g++ -std=c++17 -O3 -fPIC -fopenmp -shared "$1" -o engine/deep.tmp.so; mv engine/deep.tmp.so engine/deep.so; }
build engine/deep_v36_first.cpp
BIO_HETERO=1 python experiment36.py --seed 3561 --queries 4 --output replay/v36_3561.json --all-cell
BIO_HETERO=1 python autonomous36.py --seed 3562 --output replay/v36_auto3562.json
python cell_challenge.py
mv cell_challenge.json cell_challenge.npz replay/
build engine/deep_v36_receptor.cpp
BIO_HETERO=2 python experiment36.py --seed 3563 --queries 4 --output replay/v36_3563.json
python ligand_challenge36.py
mv ligand_challenge36.json ligand_challenge36.npz replay/
build engine/deep.cpp
BIO_HETERO=1 python autonomous36.py --seed 3562 --fast-gaba 2 --modes autonomous --output replay/v36_fast3562.json
BIO_HETERO=2 BIO_THREADS=2 python autonomous36.py --seed 3564 --fast-gaba 2 --modes autonomous external --output replay/v36_holdout3564.json
BIO_HETERO=2 BIO_THREADS=2 python autonomous36.py --seed 3565 --fast-gaba 2 --modes autonomous external --output replay/v36_holdout3565.json
python verify36.py replay
