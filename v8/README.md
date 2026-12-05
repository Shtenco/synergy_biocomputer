# SYNERGY APEX BIO V8 — physical fast synaptic binding

Research prototype; not a calibrated human brain model, AGI, or superintelligence. V7 mixed algorithmic memory banks with a separate conductance simulator. V8 tests whether a new association can instead be stored and recalled within the full five-compartment simulator without an external learned decoder or associative dictionary. It preserves the V3 scaled V2 electrical/chemical mechanisms (11 channel families, 22 ligand fields and 33 reduced receptor pathways). The original simulator is unchanged on a control trial when fast plasticity is disabled: all 29 common outputs except elapsed time match bitwise.

## Local physical rule

For designated excitatory contacts, add a transient fast conductance `fast[e]` (nS) to the baseline conductance. Presynaptic transmitter arrivals accumulate a local trace with 12 ms decay. A physical postsynaptic AIS spike during a permissive write window causes a bounded update `fast += gain * trace * (1 - fast/maxg)`. Fast conductance decays with tau = 3000 ms and enters the actual chemical synaptic event amplitude. This is an engineering phenomenological three-factor Hebbian approximation, not a validated biochemical model. No forced spikes, no target-specific current during read, no external class readout training, no dense matmul or BPTT. The write schedule and key/value coding are designed and supplied, not learned; there are four added scalars per chemical contact (fast, its time, presynaptic trace, its time), and four neurons per key/value. Only selected fast contacts are permitted to learn in these experiments. All states reset between episodes, so this is within-episode one-shot association, not persistent lifetime knowledge.

## Protocol and results

Three key groups (L4 cells 36..47), three value groups (L5 56..67), two distractor groups (L4 48..55), 144 added key-to-value chemical contacts. Within each episode three key/value associations are presented in varying order, followed by four distractor pulses. The key precedes its observed value by 12 ms. Query uses only the key, after 90 or 300 ms from last value presentation. Default small tonic drive (220 pA) is equal for all value cells. Score by mean dendritic voltage; secondary score by spike count + a small somatic tie-break; strict unique-spike score requires correct group to have a strictly larger count than all others. An all-zero spike count is not a correct spike response.

Pilot: topology seed 101, one fixed episode, 9 gain/cap combinations. All correct; select middle gain 16, cap 25 nS before additional tests. Three other topology seeds (102,103,104); per seed standard set 36 unique episodes balanced by queried key and target. Identical cases for full, frozen and erase conditions; query labels are never injected at recall. Additional conditions may reuse episodes as deliberate robustness interventions, so totals are trials, not independent unique data. No optimizer fits across episodes. Summary generated only from completed JSON files; initial batch interrupted by runtime limit and completed conditions were rerun separately. Unfinished runs are not counted.

- Standard 90 ms: 108/108 correct by dendritic and strict unique-spike metrics. Frozen: 35/108 dendritic, 36/108 strict unique-spike. Erase fast state 2 ms before query: 34/108 dendritic (see summary for strict spike). A short fast-decay control on one seed: 19/36 dendritic, 12/36 strict spike.
- 300 ms: 54/54 correct on three seeds; frozen 6/18 on one seed. Stochastic transmitter release: 54/54; repeated values (not permutations): 72/72; 0.05 ms time step: 18/18. All correct in both dendritic and strict spike metric for these trained tests. Repeated-value frozen comparison 6/36 dendritic on one seed. No nonfinite recorded voltages or invalid voltage samples per original solver criterion in completed tests. The weak default control is meaningful for causality, not a claim of superiority over a dictionary or neural model on real tasks.
- Regional experiment: V7 directed 10-region architecture, 4 nS background bridges, with designed sensory-to-thalamus and hippocampus-to-PFC relays, 16 nS selected after a separate pilot seed. 144 fast connections from thalamic keys to hippocampal value neurons. No tonic output or value-cell current at recall. Full 1,000 cells, seed 102: 9/9 strict spike vs 0/9 frozen (all output spike counts zero), 4/9 frozen dendritic. Full 10,000 cells, seed 102: one query in column 9, trained output spike counts [0,11,0], frozen [0,0,0]. Both finite. 50,000 compartments and 206,376 chemical contacts; only one column's fast memory is tested, not general intelligence or simultaneous learning across all columns. Region names and coding are engineering labels. This experiment does not prove that all ten functions of the brain emerged.

## Reproduce

Python 3.13.5, numpy 2.3.5, numba 0.65.1; standard library otherwise. The GitHub checkout has `v3` and `v8` sibling directories; archive has `APEX_BIO_V3` and `APEX_BIO_V8` siblings. Set `BIO_V3` if necessary.

```
python -m pip install -r requirements.txt
python patch_core.py
python equivalence.py
python binding.py --pilot
# Exact principal and robustness runs:
python reproduce.py core
python reproduce.py extra
python regional.py pilot
python reproduce.py regional
python summarize.py
```

First compilation can be slow. 10,000-cell simulations need significant memory; do not run them concurrently on a 4 GB machine. Timing excludes/depends on compilation and hardware, not a throughput benchmark. `summary.json` aggregates complete raw JSON runs. `MANIFEST.sha256` verifies source and data. The repository contains source, per-run compact results and protocol; the downloadable archive also includes original V3 dependencies. Recreate fast state by replaying each episode; no long-term trained checkpoint is asserted.

## Next falsifiable gates

1. Overwrite one remembered fact with a conflicting new one while preserving unrelated facts. Introduce local heterosynaptic depression and gating; compare with positive-only plasticity and exact key-value memory.
2. Endogenous novelty-based write gating (remove externally scheduled write windows); reject false writes during recall, test interference and long delays beyond tau.
3. Increase keys and values, use overlapping random sparse distributed codes and novel combinations. Replace hand-assigned interfaces with learned sensory and semantic assemblies; test novel variable binding, multiple simultaneous queries, causal graph reasoning.
4. Integrate previous Russian character/word corpora with physical contacts. Evaluate on document-held-out natural Russian data, against n-gram, GRU, SSM and Transformer at comparable data and resource budgets; require improved generalization/calibration, not synthetic task scores only.
5. Train regional recurrent connections and actual dynamic routing. Test scaling with active modules and ablations rather than merely replicating cells. Evaluate robust oversight, controllability, resource limits, error detection and safe shutdown in bounded environments.
