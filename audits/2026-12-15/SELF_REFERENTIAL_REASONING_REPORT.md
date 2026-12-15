# APEX BIO — SELF-REFERENTIAL COGNITIVE ENGINE

Research iteration, 2026-12-15. Parent: UNIFIED CONTINUOUS REASONING. Physical history now supplies the exclusion mask for further reasoning. This is a bounded graph traversal experiment with engineered control, not evidence of general intelligence, consciousness, or superintelligence.

## 1. Architecture and causal hypothesis

`native/build_self_history.py` derives a new worker from `deep_continuous_history.cpp`. `self_history40` reads current history B assembly spikes over wash, pulse and tail windows. It filters the raw next states by that actual read and the original measured source. There is no accumulated software `seen` in the scheduler. A single prior read (`previous`) is overwritten after each hop and is used exclusively as a consistency witness. A mismatch between current and previous physical read, or a failed/extra write, produces status 4 (history fault). The controller does not recover missing memory from the witness. It may already have performed a local write before detecting inconsistency; this is fail-closed termination, not transactional rollback of all dynamics. Origin, frontier, counters, threshold, phase timings and budget are still engineered digital control.

Only new states (relative to current history and source) are stimulated into their recurrent history pair. No previously visited history pair is refreshed by host input. Two alternating inference banks execute learned physical transitions without global reset within an episode; context and independent witness remain active. Physical history is cumulative unordered membership, not a representation of inference order or causal provenance. The host does not calculate the next state from adjacency; the independent report uses a separate graph oracle after execution. The solver is limited to <=2000 cells and is not a large checkpoint loader.

The matched `blind` control bypasses the history exclusion mask when scheduling but leaves physical history read/write and consistency checks enabled. It still excludes the source. This isolates the contribution of using history for traversal, not the contribution of recurrent memory to all cognition. The `history_cut` control disables both learned history links before the episode; the failure of the first nonempty write must be detected. No late partial lesion, adversarial false history, or recovery test has yet been run. Distinct trials on the same seed reuse trained weights; they are not statistically independent populations. The new seeds are physical configurations of familiar graph motifs, not a blind sample of arbitrary problems.

## 2. Frozen protocol and results

Calibration seed 892001: 10/10, including two blind cyclic trials hitting the budget and one failed write detected. Frozen source, native library, parameter hashes and trial plans are in `evidence/self_history/frozen_protocol.json`. Test seeds 892011 (chain), 892012 (cycle with branches), 892013 (branch/merge with cycle). Each uses 1300 modeled cells, 10400 compartments, 8 possible states, 4096 trained history contacts. Configuration reused from earlier history pilot, with 10-hop budget and one-step budget control. Three cue delays: 20, 60 and 100 ms model time. All test episodes use the same frozen schedule/threshold. No tuning after test outcomes.

| Test condition | Exact according to protocol | Steps | Expected termination |
|---|---:|---:|---|
| Intact | 12/12 | 55 | complete 12 |
| Cut operator | 3/3 | 3 | complete empty 3 |
| No cue | 3/3 | 0 | no-cue 3 |
| Budget | 3/3 | 3 | incomplete 3 |
| History cut | 3/3 | 3 | history fault 3 |
| Blind to history | 6/6 | 56 | complete 2, incomplete 4 |
| All | 30/30 | 120 | outcome-specific |

All 120 raw physical transitions, their native frontiers and next-state sets match the independent oracle. Both original context and independent witness are correct at all 120 measured hop windows and final reads of all 30 trials. History consistency holds in 117/120 windows, the 3 failures are the intended history-cut control. With intact history the 12 main tasks yield 52 new entry observations, 154 prior entry observations retained and 0 repeated scheduled states. Across all controls and main trials there are 94 new entries and 384 retained entry observations. These count repeated observations rather than unique concepts. Max measured native interval is 280 ms (blind budget-limited control), intact max 226 ms. No global resets within inference, no invalid compartment steps, all exported graph indices and weights exactly unchanged within each test seed.

## 3. Matched causal test

Each blind trial matches one intact trial in seed, source, delay, witness, trained graph and all settings except exclusion of observed history. The rows below report hop counts, including final empty hop in completed trials. The final recorded history happens to match even in the four budget-limited blind trials; completion status, repeated work and stopping behavior distinguish them.

| Seed | Cue delay (ms) | Intact hops | Blind hops | Blind scheduled revisits | Blind outcome |
|---|---:|---:|---:|---:|---|
| 892011 | 20 | 8 | 8 | 0 | complete |
| 892011 | 100 | 8 | 8 | 0 | complete |
| 892012 | 20 | 5 | 10 | 13 | budget incomplete |
| 892012 | 100 | 5 | 10 | 13 | budget incomplete |
| 892013 | 20 | 6 | 10 | 10 | budget incomplete |
| 892013 | 100 | 6 | 10 | 10 | budget incomplete |

Paired cyclic cases: 4/4 complete with history filtering, 0/4 complete without it; 0 vs 46 repeated scheduled states. Intact: 38 hops over the six pairs; blind: 56 hops, 18 extra (47.37% more relative to intact). For cyclic cases alone, 22 vs 40 hops. A finite traversal with a traditional visited set also solves this benchmark exactly; no intelligence/compute superiority over symbolic BFS is established. The deliberately blind control is not a competitive BFS baseline.

## 4. Engineering and provenance

Parent 1017 manifest entries verified before modifications; all original files except Makefile and README remain exact. New generated C++ compiled and independently tested; full historical library build initially timed out at the final targets, remaining required libraries built separately. New and previous unit tests executed together in optimized Python: 247/247 (233 old +14 new). Full logs and frozen protocol included. The report independently validates recorded raw vectors, plan identities, teacher data, masks, time, scheduling against measured history, expected stop status, independent oracle, and matching causal pairs. This is a reanalysis of actual records, not third-party replication. Tampering checks reject missing and falsified history, frontier, outputs, status, clock, reset, teacher and source identity. New protocol metadata is not a cryptographic attestation of an external run.

Both original large checkpoints were checked again against embedded file hashes (5/5 each); manifest pins and SHA-256 stored in `evidence/self_history/state_integrity.json`. No new native roundtrip on the large models was performed in this iteration. Principal state: 62700 modeled cells, 501600 compartments, 629184 graph contacts, 247232 protected contacts, cursor 2600. Existing RULES CANDIDATE: 631488 graph contacts and 249536 protected contacts, cursor 2600. Both unchanged; no new training or deployment. No 25 historical behavior tests on active new controllers or external-language tests. No Google Drive/GitHub mutation.

## 5. Reproduction

Linux x86-64, pinned Python dependencies, C++17/OpenMP. One native instance per process. From root:

```sh
make build guarded novelty transaction isolation predictive auto-revision recursive continuous history self-history
OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
python -O -m apexbio.self_history_report --out /tmp/self_history_verified.json
for seed in 892001 892011 892012 892013; do
  OMP_NUM_THREADS=1 python -O -m apexbio.self_history --seed "$seed" --out "/tmp/self_history_$seed.json"
done
```

A fresh build may have a different binary hash by compiler/ABI. Recorded evidence validates against frozen original hashes; use a separate fresh experiment directory for any new records. Do not replace the frozen records. The full engine `deep.cpp` and past generated solvers remain unchanged. The archive contains source, not executable libraries or large physical snapshots.

## 6. Next gates (not implemented)

1. Mid-thought checkpoint: serialize and authenticate the physical files, domain configuration, active inference bank parity, origin, frontier, last measured history consistency witness, elapsed clock, remaining budget and pending write status. The existing four physical files do not contain `continuous_domains` or the controller's local variables. Prove byte-exact and pulse-exact resume against uninterrupted execution in a fresh process. Test corrupt/missing/wrong ABI checkpoint rejection and atomic publication; no false completion. A safe suspend boundary must not erase active independent memories. Do not claim persistence until actual fresh-process continuation is verified.
2. Replace digital origin/frontier/termination bookkeeping with learned physical selection and gating. Encode ordered and typed inference provenance, not merely visited nodes; test late targeted lesions, conflicting and uncertain hypotheses, and compare to symbolic traversal.
3. Validate bounded worker ABI and allocate collision-free resources in large candidate before integration. Verify preservation of all old weights/masks and dynamic coexistence, complete historical 25 active regressions and pending isolation tests. Continue language training only with a verified checkpoint and rollback.
4. Independent external Russian language and reasoning benchmark with no leakage, generalization to new relation types and unseen structured tasks, sample and compute efficiency comparisons to strong baselines. General intelligence remains a research objective.

Promotion: FALSE. The experiment provides causal evidence that readout of physical recurrent history can control stopping and avoid redundant work on finite graphs, while preserving two concurrent memories. It does not establish open-ended introspection, learned autonomous planning or free speech.
