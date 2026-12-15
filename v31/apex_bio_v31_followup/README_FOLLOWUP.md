# APEX BIO V31 — integration and resumable training

Research prototype, not a validated human brain or AGI. Original V31 archive retained unchanged. New 500k migration: 36,224-contact V31 causal graph, 49,018,560 total conductance slots. 24,501,088 old capacity weights copied by deterministic destination/local slot; 8,192 new slots per bank. V27 base and chain23, V24, V25, V26 and imported V31 graph checked before/after. Former V29-R graph is preserved in the parent archive, not simultaneously enabled. 3/3 isolated causal phrases, cut abstention, 11/11 ten-hop states. Migration used legacy fast-event kinetics.

## Training and checkpoint
Six distinct audiovisual records, 36 ms simulated, 377,164 distinct spiking cells, 219,765,801 arrivals, 90,794,092 bank weight-update events, zero invalid voltages. Old graph weights frozen, disabled during sensory learning. No proof of new linguistic or semantic knowledge. First attempted four-record run finished but checkpoint failed because a local variable shadowed Python os; failure log preserved. Fixed run reproduced spike/update counts, saved at index 4, and resumed in a separate process with 3 instead of 4 threads through index 6. Independent 2k-cell checkpoint test reproduced final state and spikes exactly. 500k restart verified by successful loading and continuation, not compared against an uninterrupted six-record run.

Checkpoint separate: APEX_BIO_V31_stream_checkpoint.tar.zst; SHA-256 e2f98960af6015be86982a262a00bf8dc48e41bb3830ac135c915df4b8e09f30. Native trusted binary state, not portable across arbitrary ABIs. SHA-256 checks in manifest.json. All old inputs and exact compiled extension binary are distributed. Retain the exact binary for resumption.

## Reproduce / resume
Extract this ZIP. Then extract the included original ZIP into the `apex_bio_v31` directory (the supplemental compiled parent .so is already in that directory). Run on compatible Linux x86_64 with Python, numpy, scipy, eSpeak, OpenMP; zstd for the checkpoint. From `apex_bio_v31`:

```
export OPENBLAS_NUM_THREADS=1
mkdir -p ../resume_test ../resume_input
# Substitute the actual downloaded checkpoint path:
tar --zstd -xf ../APEX_BIO_V31_stream_checkpoint.tar.zst -C ../resume_input
python ../apex_bio_v31_followup/stream31.py --base parents/v27_weights.npz --parent-v26 parents/parent_v26 --graph results/causal3101.npz --report results/causal3101.json --output ../resume_test/results.json --threads 4 --start 6 --stop 10 --resume ../resume_input
```
The same script accepts --stop 160000. Use small chunks with a fresh output folder and resume each committed checkpoint. Runtime extrapolation from the six-scene pilot is not a promise, and actual meaningful cognitive learning requires separate benchmarks. To rebuild engine binary (do not use it with an old native snapshot unless hash matches): `g++ -std=c++17 -O3 -fopenmp -shared -fPIC engine/deep.cpp -o engine/deep.so` from followup directory.

## Benchmarks
Eight selected historical protocols run on V31 solver with extra bank disabled: V23 6/6, V24 induction 6/6 withheld, 18/18 known; V24 8/8 ten-hop with prior (one entirely unseen chain), 7/8 after prior removal; V24 routing 24/24 incl ambiguous, gate-off 0/16; clarification 24/24 decisions, 16/16 resolutions; V25 new bijections 16/16 and constants 4/4, indistinguishable mixed 0/8; V26 reasoning-language 16/16; V27 noun 72/72, verb 40/40, compound 24/24. Separate reinitialized networks and engineered tasks, not a full unified brain benchmark. Historical coverage ledger includes archived evidence, not all rerun. Original and portable suite drivers included. Run `python historical_replay/run_suite_portable.py` from followup directory; it writes outputs in historical_replay/results (copy first to preserve the supplied evidence).

Dialogue refined interface: 24/24 constrained direct/contextual queries, 12/12 machine-side alternative plans based on physical predictions, 12/12 guarded out-of-scope requests vs 5/12 baseline on a small partly overlapping development set. Supervised lexical and explicit intent policy, not free speech. Tests on 7k network. Refined set is not a fresh independent benchmark. Official ARC-AGI-3 not run (SDK missing and DNS inaccessible). Local toy adapter test: physical, raw and random all 5/6 wins; physical mean actions 27.5 vs random 22.83. No claim of superiority or official score. No external LLM used for these tests. No GitHub publication performed in this pass.
