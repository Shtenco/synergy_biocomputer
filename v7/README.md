# SYNERGY APEX BIO V7: specialized predictive architecture

Research release, not a claim of superintelligence or a calibrated reconstruction of a brain. V7 preserves the V2 five-compartment electrical solver, the V3 scaling code, and V4 local reduced-cell learning. There are two separate experimental layers: (a) conductance-based inter-region propagation and (b) a hybrid predictive system with sparse algorithmic memory banks and reduced neural assemblies. They are not yet a single fully biophysical learned system.

## Reproduction

Tested with Python 3.13.5, numpy 2.3.5, numba 0.65.1. In the release archive, the V3 and V4 directories are siblings of APEX_BIO_V7. Install the requirements, cd into APEX_BIO_V7 and run:

```sh
python -m pip install -r requirements.txt
python hh_bridge.py
python predictive.py
python memory_plan.py
python export_models.py
```

For a GitHub checkout, set BIO_V3=../v3 and BIO_V4=../v4 when running the scripts from v7. The physical test requires `scale.py`, `bio_scaled_core.py`, and the original `bio100_v2.py`. The predictive test requires `assembly.py` and `v3_language.py`. For exact reproducibility across independent processes, floating point summation order may vary with Python hash iteration; seeds are fixed, but use tolerance for comparisons. Timings include hardware and compilation effects.

## Architecture

- Sensory bank: word prefix/suffix/last letter; phonological bank: approximate vowel-based syllable features; lexical bank: local word contexts; semantic bank: distributional nearest word from training contexts; hippocampal bank: early context and episodic key associations; prefrontal bank: skip/phase features and explicit graph search; cerebellar bank: suffix histories; neural bank: sparse V4 events and traces. The output uses three available banks selected by learned gate and confidence. Gate training uses observed next tokens on the validation set. Gate is a proxy for thalamic routing and basal-ganglia credit, not a physiological implementation. All banks are evaluated before routing; runtime efficiency is not established. Novelty increases local associative updates by 1+0.15 min(4,-ln p(target)). No dense matrix multiply or BPTT. Arrays still represent cell and contact state.
- Physical layer: 10 named regions per column, 100 original HH-type neurons each, 13 directed links per column and reciprocal adjacent-column thalamic links; 32 contacts per link, conductance sweep. Names are functional hypotheses only. All regions retain the same base cell-type distribution; not calibrated against human region-specific connectomes. Only source L5 cells get injected current. No learning in the physical propagation tests.
- Episodic memory: a 64-bit sparse cue, 8 active features, pairwise local associations and explicit overwrite depression. Compare with single-feature, exact lookup, nearest record and most recently inserted distinct record. The last comparison is not a true temporal recency model.
- Planning: explicit BFS over transition graph acquired via random interactions; failures remove invalid edges within each query. The graph was fully explored in these seeds; changes retain connectivity. Random baseline gets valid neighbors; oracle knows true graph. This is not emergent reasoning or a general RL agent.

## Measured results

- V4 Russian synthetic corpus, 96 train / 32 gate calibration / 32 test sentences, 320 next-token targets. Hybrid V7 219/320 (68.4375%) at 100, 1,000, and 10,000 reduced cells; 9-gram trained on train+validation 216/320 (67.5%). Perplexity V7 100: 2.489; 9-gram: 2.236. V7 without neural expert: 219/320 and lower perplexity (2.356). No evidence of improved neural language competence.
- Delayed pronoun: 3 independently seeded disjoint synthetic datasets (240 train, 80 calibration, 160 test at familiar length, 160 test at 12/20 distractors per seed). V7 480/480 in both test conditions. At long length, hippocampal bank removed: 228/480; 9-gram: 261/480; no neural bank: 480/480. The early-context feature is explicitly designed. Generator uses subjects and pronouns from the V4 corpus; no independent external natural-language corpus or novel lexical items. All-token accuracies are much lower: approx 31.62% familiar length and 16.12% longer length.
- One-shot memory: 27 seed/capacity/noise conditions, 800 queries each (21,600 total). At 64 facts: with two noisy bits pair 99.92%, single 55.88%, nearest 99.96%; with four noisy bits pair 74.50%, single 30.83%, nearest 82.71%. No superiority to nearest neighbor at high interference.
- Planning: 300 goal queries in each condition. After edge removals, adaptive BFS 300/300, frozen BFS 67/300, random-valid 34/300, oracle 300/300. Mean actions at success: 16.33, 7.88, 45.50, 10.52 respectively. Failed adaptive actions: 576. Each query resets the learned graph.
- HH 1,000 cells: 12 nS, three seeds, 5/3/8 active modules; no bridges: only source active. HH 10,000 cells: 50,000 compartments, 213,636 chemical contacts, 4,736 intermodule contacts, 148 spikes and 8 active modules in 3 columns vs 81 spikes and 1 active module without bridges. 120 ms, dt 0.1 ms. All 13 runs finite, zero invalid voltage samples according to solver criterion. Short duration, not proof of long-term stability; high conductances are experimental.
- Six trained V7 states saved as JSON+NPZ, with 15,320 total test predictions compared before/after reload (see model_roundtrip.json for exact count). Maximum probability difference 0 in this runtime. No pickle used.

## Research gates before strong intelligence claims

1. Replace hard-coded prefix keys and BFS with learned, recurrent variable binding and learned search policies. Use unseen symbols/structures and causal interventions.
2. Integrate functional plasticity with the full compartmental simulator; require ablations to show that trained recurrent conductances improve results vs frozen and symbolic baselines.
3. Calibrate region-specific cell morphology, connectivity, and plasticity against data; check numerical stability at multiple integration steps and long time scales.
4. Compare to strong n-grams, GRU/Transformer and modern efficient recurrent/SSM baselines at matched tokens, parameter budgets, compute and evaluation splits. Keep test data isolated and use real licensed Russian corpora with held-out documents.
5. Evaluate compositional generalization, calibration, memory interference, continual learning and forgetting, planning under partial observability, safety and controllability. Scale only after reproducible improvements. No AGI or superintelligence demonstrated.

See the full JSON files for per-seed results, control runs, route counts, exact test counts, and model persistence checks. Archive includes previous V2-V6 source and retained results. Legacy results are provided as provenance, not independently re-run in this release.
