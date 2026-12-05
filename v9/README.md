# SYNERGY APEX BIO V9 — revisable physical synaptic memory

Research prototype, not a biological reconstruction, AGI or superintelligence. V9 adds local burst-triggered depression to V8's five-compartment conductance-based solver (11 channel families, 22 chemical fields, 33 reduced receptor pathways). It tests replacement of an association without erasing unrelated associations, and conductance-only checkpoint/restore.

## Rule and assumptions

Each designated fast excitatory contact has a separate last successful arrival timestamp. In a permissive write window, a successful transmitter arrival after >40 ms without a successful arrival triggers `fast[e] *= 1-depression` before the chemical current is computed. The original bounded Hebbian potentiation on physical postsynaptic AIS spikes remains unchanged. The default experiment uses depression 0.95, gain 16, conductance cap 25 nS, decay tau 3000 ms. With depression 0 and empty initial state, all 30 common outputs except wall-clock time match V8 bitwise in two tests (deterministic and stochastic release). This is a phenomenological plasticity rule, not validated molecular LTD. An observed new value is externally stimulated during writing; during recall the target is not supplied. Write windows, 3 keys, 3 values, groups of four cells, and the designated 144 contacts are hand-designed. Any old association of the active key can be weakened, including a still-valid one. No dictionary, external learned decoder, dense matmul, or BPTT is used in these experiments. This does not resolve polysemy or contradictory context-dependent facts.

## Protocol

A separate pilot topology (201) tests depression 0, 0.5, 0.85, 0.95, 1 on three episodes each. Select 0.95 before testing new topologies. Each test episode presents a permutation of three key/value pairs, changes one key to a different value, then queries all three keys sequentially in randomized order. The primary score requires a unique highest spike count in the correct ensemble; ties (including no spikes) are failures. Dendritic voltage is secondary. Each seed uses 18 sampled distinct cases without replacement from the finite combinatorial task pool. Control and treatment use identical episodes and simulation seeds. Distinct topology seeds can share case tuples; this is not a test of corpus-level out-of-distribution generalization. Robustness conditions reuse/modify cases deliberately.

| Condition | Revised key (strict spikes) | Unchanged keys |
|---|---:|---:|
| V8 equivalent, no depression, 3 topologies | 11/54 | 106/108 |
| V9, 3 topologies | 53/54 | 108/108 |
| Stochastic release, seed 202 | 12/12 | 24/24 |
| Three consecutive revisions, seed 203 | 12/12 | 24/24 |
| 600 ms delay, seed 204 | 9/9 | 18/18 |
| dt 0.05 ms, seed 202 | 6/6 | 12/12 |
| Repeated same fact, seed 204 | 8/9 | 18/18 |

The V9 main dendritic score is 54/54 revised and 108/108 unchanged. All completed runs report finite recorded voltages and zero invalid samples under the inherited criterion. Note failure cases in the raw data. No statistical generalization beyond these small synthetic tasks is asserted.

## Persistent fast state

A checkpoint stores only fast conductance and a SHA-256 fingerprint of topology/mask. Other states (membrane voltage, ion concentrations, chemical fields, release resources, timing traces, etc.) reset at each separate run. Conductance decays during simulated time, not automatically during real offline time. Thus this is resumable synaptic memory, NOT continuous whole-brain state or biological long-term consolidation. 18 episodes on topologies 205–207: 54/54 initial recalls, 18/18 revised facts and 36/36 retained facts after a subsequent write; all 54 paired recall predictions and resulting conductance arrays are identical before/after serialization. Mismatched topology is rejected. The original 36 compressed NPZs are in the downloadable release; `checkpoint_bundle.json` contains byte-exact base64 copies with SHA-256, decoded by `restore_checkpoints.py`.

## Regional pilot

V8 regional circuit: 1000 neurons, 5000 compartments, 20796 chemical contacts. Completed ONE paired episode on seed 102, zero tonic current during recall. V9 revised response spikes [0,4,0] (target 1), V8 [16,5,0]; both retained the other two facts. Invalid samples zero. The larger planned regional suite exceeded the runtime limit; only the one completed pair is in the report. This is preliminary, not a replicated regional benchmark. BIO-10000 was not rerun in V9.

## Reproduction

Python 3.13.5, numpy 2.3.5, numba 0.65.1. Repo `v3`, `v8`, `v9` sibling directories, or archive `APEX_BIO_V3`, `APEX_BIO_V8`, `APEX_BIO_V9`. CPU only; first numba compilation can be slow. Run from V9 directory:

```sh
python -m pip install -r requirements.txt
python patch_core.py
python verify.py
python overwrite.py --pilot --seed 201
for seed in 202 203 204; do
  python overwrite.py --seed "$seed" --count 18 --dep 0
  python overwrite.py --seed "$seed" --count 18 --dep .95
done
python overwrite.py --seed 202 --count 12 --dep .95 --noise
python overwrite.py --seed 203 --count 12 --dep .95 --revisions 3
python overwrite.py --seed 204 --count 9 --dep .95 --delay 600
python overwrite.py --seed 204 --count 9 --dep .95 --mode repeat
python overwrite.py --seed 202 --count 6 --dep .95 --dt .05
python checkpoint.py
python regional_overwrite.py --count 1
python summarize.py
```

Runtimes depend on hardware and are not scientific throughput benchmarks. Verify checksums before modifying results. `restore_checkpoints.py` materializes original states from the JSON bundle without executing code from checkpoints.

## Next gates (not implemented here)

- V10: learn when to write, using independent sensory evidence and locally computed surprise; protect memories during retrieval; evaluate false writes and false suppression. Do not equate arbitrary surprise with correctness.
- Context-conditioned memory: same cue, distinct valid meanings in differing contexts; use distributed overlapping code and local inhibitory competition instead of forced one-key/one-value replacement. Test held-out combinations and interference capacity against dictionary/nearest-neighbor and neural baselines.
- Biochemical consolidation: independently fit multiple timescales and measure retention across long delays; distinguish persistent conductance storage from full simulator state.
- Learned language: retain physical local learning; test natural Russian document-held-out corpus with matched n-gram/GRU/SSM/Transformer comparisons and perplexity, calibration, compositional generalization. A lookup task does not establish language reasoning.
- Regional scale and oversight: replicate tests across topologies and multiple active columns; isolate resources and bound actions; require uncertainty, intervention, and reliable stopping before expanding task scope.
