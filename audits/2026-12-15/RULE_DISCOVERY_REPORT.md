# APEX BIO — Autonomous Rule Discovery / three-hop relational inference

Date: 2026-12-15. Continuation of UNIFIED ABSTRACT REASONING. Principal checkpoint 2600 unchanged. No external writes to GitHub or Drive. Research candidate only; no claim of AGI or superintelligence.

## 1. Provenance and approach

The previous source archive's 893/893 manifest entries were checked before changes and again before writing this report. Native deep.cpp and compiled deep.so matched the previous frozen source/engine hashes. The existing 177-test suite was retained. New modules implement directed relational inference from observed edges, not externally supplied transitive answers.

- `apexbio.rule_discovery`: six anonymous symbols with a five-node directed chain and isolated node. Three stages receive only repeated single-edge demonstrations (four distinct edges per graph). No two-hop or three-hop target is taught. The native recurrent context is loaded by one initial stimulus, followed by 20, 60 or 100 ms simulated delay. A content-independent read gate opens the three learned links; no intermediate class or path is injected. Each hop has its own physical output layer. All responses are decoded as the set of ensembles reaching four spikes. A correct set requires both completeness and exclusion of spurious ensembles.
- `apexbio.branching_reasoning`: transfers the frozen gain and timing to three additional graph configurations: branching and joining, cycle with a branch, converging and diverging paths. Native consolidation mode 3 retains multiple observed outgoing edges. Mode 1 is used in the linear test. No topology-specific calibration.
- `apexbio.rule_discovery_report`: validates frozen seed plans and source/engine hashes, recomputes labels independently using Boolean adjacency matrix powers, checks each recorded spike vector, memory windows, completeness and weights-exact metadata. It checks recorded evidence; it does not replace running the physical solver.

The architecture engineers layer structure and maximum depth three; it does not independently invent graph traversal, learn arbitrary relation algebra, or discover causal structure from unlabelled real-world observations. Directed edges are observations, not proof of causality. Missing paths are treated as absent in the closed experimental graph; this is not open-world negation. The symbolic adjacency-matrix control is exact. The 111 expected new target activations below include repeated trials at different delays, not 111 distinct relations.

## 2. Calibration and independent tests

Development seeds 888001 and 888002, candidate 0 (gain 2.0, query 60 steps, tail 170 steps): 28/28 (12 primary, 16 controls). Frozen protocols are in `evidence/rule_discovery/frozen_protocol.json` and `evidence/branching_rules/frozen_protocol.json`. Each test is a simulated episode, not an independent biological measurement. Six new physical configurations, 800 simulated cells and 6,400 compartments each.

| Test | Complete episodes | Exact outcomes | Primary | Causal controls |
|---|---:|---:|---:|---:|
| Linear 888011–888013 | 78 | 78 | 54/54 | 24/24 |
| Complex 888111–888113 | 82 | 80 | 52/54 | 28/28 |
| Combined | 160 | 158 | 106/108 | 52/52 |

All 160 memory readouts identify the expected source or empty source; no premature output spikes; no invalid compartment steps; exact learned weights before/after evaluation. There are 108 primary trials (36 at each delay); 36/36 at 20 ms, 36/36 at 60 ms, 34/36 at 100 ms. Controls cut first, second, or third learned path or withhold the initial cue, 13/13 per condition. Controls require the exact expected set at every layer, not necessarily silence at all layers.

| Exact-hop result | 1 | 2 | 3 |
|---|---:|---:|---:|
| Nonempty expected answer, exact | 77/78 | 56/57 | 38/39 |
| Empty expected answer, threshold-silent | 30/30 | 51/51 | 69/69 |
| Empty expected answer, strictly zero spikes | 30/30 | 51/51 | 66/69 |
| Novel target activations present | — | 69/69 | 42/42 |
| Direct-only baseline exact, primary | 108/108 | 51/108 | 69/108 |
| Symbolic graph traversal exact, primary | 108/108 | 108/108 | 108/108 |

All 111 novel targets (source,target not an observed direct edge) were present, but two episodes included three extra threshold-reaching ensembles. These are counted as failures. Seed 888112, source 5, 100 ms: first-hop extra group 3 (7 spikes), second-hop extra group 2 (4 spikes). Seed 888113, source 4, 100 ms: third-hop extra group 3 (4 spikes). Neither test was retuned. Underlying cause of these false activations remains unresolved. No missing target ensembles were detected. Promotion gate remains false.

## 3. Physical integration candidate

`apexbio.integrated_rules` uses the existing recurrent memory B layer of the principal snapshot and allocates 12 previously unused explicit reserve groups (31 free before allocation). Three new links learn A→B, B→C, C→D in all three layers, with only single-edge demonstrations. Three source/target training presentations stimulate the corresponding layers simultaneously; exact source and teacher activation is checked before consolidation. New graph links disabled by default. Main checkpoint remains intact. New snapshot has 62,700 simulated neurons, 501,600 compartments, 631,488 graph contacts (+2,304), 249,536 protected cognitive contacts (+2,304). Cursor remains 2600; no additional corpus transitions were trained.

| Integration trial, 20 ms delay | Exact outputs |
|---|---|
| Cue A, full path | [B], [C], [D] |
| Cue A, cut second link | [B], [], [] |
| Cue D, no outgoing edge | [], [], [] |

3/3 completed trials. All historical graph paths in the saved mask plus integrated grammar were enabled alongside the new working-memory/relational paths during these specific tests. Output spike counts: intact [[0,52,0,0],[0,0,64,0],[0,0,0,64]]; cut second [[0,52,0,0],[0,0,0,0],[0,0,0,0]]; no path all zero. No premature output spikes and no invalid compartment steps. Three cases are only a pilot, not comprehensive integration.

Independent fresh-worker comparison `apexbio.integrated_rules_report` confirms all 629,184 old contact indices and weights (SHA-256 in `integration_verified.json`), old topology, registers, saved enable masks, identical training history and disabled new links. Dynamic state files may differ because teaching advances simulation. Both principal and candidate independently roundtrip all four physical files, and short repeat continuation matches; 944/944 lexical links verified in each. All 25 historical behavioral regressions with the new active paths are still pending. No fresh natural-language evaluation.

Parent manifest SHA-256: `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`.
Candidate manifest SHA-256: `bf97a15b5f76244d078bbd700fc4f36a6086e7b785af546b569b86fd5f094894`.

## 4. Reproduction

Linux x86-64, Python with pinned NumPy, C++17/OpenMP. Extract source archive and state archives separately. Commands below assume working directory is source root, the state directories are siblings, and output filenames do not already exist. Run each network in a separate OS process (native global state). New experiment records remain immutable.

```sh
make build guarded novelty transaction isolation predictive auto-revision
OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
python -O -m apexbio.rule_discovery_report
# Fresh runs in /tmp, not overwriting evidence:
for s in 888011 888012 888013; do
  OMP_NUM_THREADS=1 python -O -m apexbio.rule_discovery --seed "$s" --phase test --candidate 0 --out /tmp/rule_$s.json
done
for s in 888111 888112 888113; do
  OMP_NUM_THREADS=1 python -O -m apexbio.branching_reasoning --seed "$s" --phase test --candidate 0 --out /tmp/branch_$s.json
done
P=eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787
C=bf97a15b5f76244d078bbd700fc4f36a6086e7b785af546b569b86fd5f094894
python -O -m apexbio.cli roundtrip --cp ../TRANSACTION_PARENT_2600 --pin "$P" --out /tmp/parent_roundtrip.json
python -O -m apexbio.cli roundtrip --cp ../RULES_CANDIDATE_2600 --pin "$C" --out /tmp/candidate_roundtrip.json
python -O -m apexbio.integrated_rules_report --parent ../TRANSACTION_PARENT_2600 --pin "$P" --candidate ../RULES_CANDIDATE_2600 --candidate-pin "$C" --out /tmp/comparison.json
python -O -m apexbio.integrated_rules assay --cp ../RULES_CANDIDATE_2600 --pin "$C" --source 0 --delay 200 --mode intact --out /tmp/path_inference.json
```

195/195 optimized unit tests pass, including 18 new tests for oracle correctness, false result/coverage rejection and persisted integration reports. First aggregate native build hit the execution timeout, remaining targets were built in the subsequent call; final full optimized suite completed. No uncompleted run is counted.

## 5. Next gated milestones

1. Diagnose the three unexpected ensembles at 100 ms; use paired selective isolation and time-resolved spike trace, independent new seeds, require exact sets with no extra or missing targets.
2. Replace fixed three-layer architecture with learned reusable transition operator and autonomous stopping criterion; test held-out path depths, loops, branching and ambiguous evidence. Compare symbolic BFS and recurrent network at matched training data, latency and resources.
3. Integrate with prediction-error feedback without explicit target selection; demonstrate safe correction and retention with native controls.
4. Finish all 25 historical regressions on active new integrated candidate, all three delays and all sources/cuts; keep candidate disabled until gate passes.
5. Evaluate external natural Russian text and relation extraction; distinguish symbolic host preprocessing, actual neural computation and ordinary statistical controls. Do not claim general intelligence or superintelligence until independently demonstrated across challenging domains.
