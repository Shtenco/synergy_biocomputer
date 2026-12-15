# APEX BIO V29-R — OMEGA CAUSAL MIND

Reconstruction from the exact V28 parent (80/80 manifest entries, parent solver byte-identical) plus the V30 delayed-window learning principle. Not a byte-identical restoration of the missing original V29, calibrated human tissue, unrestricted language, or AGI.

## Measured results (2026-12-06)

- Causal speech: independent seeds 2903 and 2904, 5,600 cells, 28,032 and 27,776 contacts. Fast memory 24/24 complete strict phrases; consolidated memory 24/24. Simultaneous-only control 2/24. Cut causal, memory, property, binding, replay and agreement paths: each 0/6 full phrases. Unknown mechanism: 6/6 abstentions. Continuous mixed causal phrases: 6/12 at 30ms, although outcome strict scores were 12/12. Four test objects excluded from outcome training, three actions and two actors. Grammatical banks and local E-to-I relay are engineered; the associations are learned from actual physical spike windows. Word ordering and noun-case rendering are diagnostic software.
- Matched morphology on 4,200 cells, seeds 2901–2903. Same weights and query lists. Fixed profile selected on separate seed 2900 fast-only calibration: [2,8,5,3,30,15,10,0.03,0,1.5]. Secondary slow-profile calibration did not improve its baseline. Actual independent comparator is V28 slow profile. Separate phrases 62/72 -> 66/72, consolidated 57/72 -> 65/72, continuous 30ms 3/36 -> 32/36, continuous 100ms 3/36 -> 35/36. Historical original V29 reported 33/36 under a different comparison, not directly surpassed. These are morphology probes, not causal dialogue.
- Full migration: 500,000 cells, V27 base weights after 12-record stream, V23–V26 weights and topology preserved exactly. A 28,032-contact seed-2903 graph relocated by 20,000 cells to seed 42. Two alternative actions: 2/2 strict complete causal phrases; causal path disabled 0/1, abstention. Old ten-hop path: all 11 states correct. All five equality checks true before and after. 78.5 ms simulated; 2,096 distinct spiking cells; 311,511 arrivals; zero invalid voltage steps, zero weight updates. Full-scale causal run used legacy fast-event kinetics, not the independent new receptor profile. Separate diagnostic paths, not simultaneously active full cognition.
- Original V29 source/weights not recovered. Full corpus learning, free speech, open-domain induction and new full-dynamic checkpoint remain unverified.

## Build and reproduce

```sh
cd v29
python build29.py
g++ -std=c++17 -O3 -fopenmp -shared -fPIC apex_bio_v27/deep.cpp -o apex_bio_v27/deep.so
mkdir -p results
OPENBLAS_NUM_THREADS=1 python causal29.py --seed 2903 --quick --output results/independent2903.json
OPENBLAS_NUM_THREADS=1 python causal29.py --seed 2904 --quick --output results/independent2904.json
OPENBLAS_NUM_THREADS=1 python kinetics29_initial.py --seed 2900 --cal-only --output results/calibration2900.json
OPENBLAS_NUM_THREADS=1 python kinetics29.py --seed 2900 --cal-only --output results/calibration_slow2900.json
OPENBLAS_NUM_THREADS=1 python kinetics29.py --seed 2901 --profile 2 8 5 3 30 15 10 .03 0 1.5 --output results/kinetics2901.json
# Repeat kinetics with seeds 2902 and 2903.
```

Full reproduction requires the original V28 archive distributed separately, including its nested V26 archive. Extract V28 into parent_v28 and its V26 ZIP into parent_v26, then run:

```sh
OPENBLAS_NUM_THREADS=1 python full29.py --base parent_v28/apex_bio_v27/stream27_b/weights.npz --parent-v26 parent_v26 --graph results/independent2903.npz --report results/independent2903.json --output results/full29.json --threads 3
```

Linux C++17/OpenMP, Python NumPy; earlier sensory code also requires SciPy/eSpeak. The full independently verified local release is APEX_BIO_V29_R_reproducible.zip (142601376 bytes, 65 entries, SHA-256 cfaf0904b6f82d31d0dc81f2e975786bd7e0c572e59539fc9e3f5e5b26886dcd). Raw results, trained graph weights, SHA256SUMS and immutable V28 are included there; the original large archive and new binary graphs are not yet committed here. Adaptation29 and verbalize30 are retained V30 experiments, not new V29-R results.
