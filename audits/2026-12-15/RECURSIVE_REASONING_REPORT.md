# APEX BIO — RECURSIVE REASONING ENGINE

Date: 2026-12-15. Research continuation of UNIFIED RULE DISCOVERY. No new principal checkpoint, no language-training advancement, no deployment or claim of AGI/superintelligence.

## 1. Provenance and architectural change

The 930 entries of the incoming `FILE_SHA256.json` matched before modification. Previous experimental modules and evidence retained unchanged. The base solver `native/deep.cpp` is unchanged. A new separate library `native/deep_recursive.cpp` includes this solver and adds `recursive37`; it deliberately rejects networks larger than 2,000 cells. Source package excludes platform-specific shared libraries. First two runs of the new wrapper failed with SIGSEGV at its ABI invocation; a log is retained. Adding linker flag `-Wl,-Bsymbolic` to the new library fixed the observed crash in subsequent runs. Symbol interposition is a plausible explanation, not a proven root cause. No crashed run is included in results. Existing library build/link flags remain unchanged.

Previous architecture required three distinct learned transition layers. The new worker learns one operator from separately presented directed edges: source and teacher stimuli activate ensembles, `f30_capture_pre`/`f30_observe_post` capture activity, `f27_consolidate(...,mode=3)` learns multiple outgoing edges. No transitive closure target is demonstrated. The existing two-bank recurrent-memory circuit retains one cue. Python sends the initial cue once, waits, and calls a single C++ function. The function reads the memory bank using measured spikes and rejects no cue or ambiguous cues. It repeatedly stimulates the source ensembles corresponding to the previous *measured* frontier, applies the learned physical operator, collects destination spikes, removes visited nodes and continues until no unseen nodes remain or a budget is reached. It does not read adjacency lists or inspect graph weights to compute the next frontier. It does inspect the engineered source/destination group mapping. The evaluation oracle uses the taught edge list only outside the controller, after the physical run.

The native controller uses an engineered breadth-first frontier/visited algorithm. It resets the **entire transient dynamics of the isolated worker** between hops and re-stimulates the measured frontier internally. This is not continuous neural-only reasoning, emergent planning, autonomous rule-algebra discovery or safe operation on the existing 62,700-cell state. The visited set prevents repeated expansion; revisits can indicate convergence as well as cycles and are not a certificate of cycle detection. The finite benchmark treats missing graph edges as absent, not as open-world negation. Termination on silence is sound only when the learned physical transition is faithful; it is not a general guarantee against lost spikes or unobserved evidence. A budget stop is a partial answer and never a completion certificate.

## 2. Frozen experiments

Two development seeds 889001/889002 (22/22), followed by frozen protocol for four new eight-node configurations, then a frozen extension to 12/16 nodes on three new configurations. The latter changes only size and default budget (10 to 20), not gains, time windows, threshold, learning mechanism or solver. For the deliberately truncated controls, the budget is 1 or 3 respectively. Each seed represents a fresh physical simulation and a permuted graph/node allocation. Some motifs overlap development families; no claim of fully held-out topology distributions. Only observed single-edge demonstrations are used. Common parameters: gain 2.0, threshold 4 summed spikes, cue read 100 steps (10 ms), re-stimulation 30 steps (3 ms), tail 60 steps (6 ms). 20 and 100 ms memory delays for primary trials, 60 ms for controls. Durations are simulated, not wall clock. Training and assessment use the same learned physical weights; assessment did not change any graph weights.

| Seed | Nodes | Cells | Episodes | Exact | Operator contacts | Deepest novel relation |
|---|---:|---:|---:|---:|---:|---:|
| 889011 | 8 | 600 | 22 | 22 | 1,792 | 7 |
| 889012 | 8 | 600 | 22 | 22 | 2,048 | 5 |
| 889013 | 8 | 600 | 22 | 22 | 1,536 | 4 |
| 889014 | 8 | 600 | 22 | 22 | 2,048 | 5 |
| 889111 | 12 | 800 | 22 | 22 | 2,816 | 7 |
| 889112 | 16 | 1,000 | 26 | 26 | 3,840 | 15 |
| 889113 | 16 | 1,000 | 26 | 26 | 4,864 | 11 |
| Total | | | 162 | 162 | | 15 |

Maximum operator calls 16 (15 new layers plus final empty expansion). These counts include repeated trials, not distinct biological samples. Total 669 operator evaluations. Every thresholded raw target set (including previously visited nodes) exactly matches the independent Boolean-matrix oracle; no missing or extra threshold-reaching ensembles. Cue read exact 162/162; invalid compartment steps 0. Counts below threshold are not claimed to be zero.

| Metric | Result |
|---|---:|
| Primary full reachability | 120/120 |
| Delay 20 ms | 44/44 |
| Delay 100 ms | 76/76 |
| Cut physical transition (no reachable target) | 14/14 |
| No initial cue | 14/14 |
| Deliberately truncated budget, partial result correctly marked | 14/14 |
| Strict raw hop sets | 669/669 |
| Reached target instances (source excluded) | 607 |
| Reached non-direct target instances | 493 |
| Reached target instances deeper than 3 hops | 295 |
| Primary tasks requiring depth > 3 | 64/120 |
| Revisited target instances | 66 |
| Direct-only comparator complete answers | 32/120 |
| Symbolic fixed-depth-3 comparator complete answers | 56/120 |
| Symbolic unrestricted BFS comparator | 120/120 |

The symbolic controls use the same observed edges. The unrestricted graph algorithm remains exact and can be much cheaper than a physical simulation; no measured latency/efficiency advantage is claimed. This is a demonstration of reusable learned physical transitions under a software scheduling algorithm, not a novel general graph algorithm. No inference is made about intelligence on other domains.

## 3. Verification and principal state

`apexbio.recursive_report` independently reconstructs frozen designs and exact trial identities, confirms demonstrations, contact counts, source and frozen binary identities, verifies per-hop vectors and native metadata using a Boolean-array walk and adjacency-matrix oracle. It recomputes strict raw sets, not just final reachable nodes. It detects inconsistent records; this is not an independent rerun of every experiment or cryptographic proof that measurements are genuine. An independent execution should repeat the frozen protocol. The current source archive adds 16 tests for coverage, malformed/forged records, revisits, budget exhaustion, ambiguous input, and complete report. Existing 195 tests passed before the additions; all 211 passed in the final optimized-Python run. Evidence includes logs and complete per-episode traces.

Fresh native roundtrip of both previously saved snapshots using the original `deep.so` passed 4/4 each, 944/944 lexical address checks each, short repeat continuation deterministic for each. These snapshots are unchanged and remain separate from the new isolated worker. Principal 2600: 62,700 modeled cells, 501,600 compartments, 629,184 graph contacts, 247,232 protected cognitive contacts; opt-in three-hop candidate: 631,488 contacts and 249,536 protected contacts. No physical training past 2600. Parent pin `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`. Candidate pin `bf97a15b5f76244d078bbd700fc4f36a6086e7b785af546b569b86fd5f094894`.

## 4. Reproduction

Linux x86-64, C++17/OpenMP, pinned NumPy (see requirements). Use one native network per process. Run from source directory; fresh outputs must not exist. Frozen artifacts preserve original hashes; compiled binary hashes can differ across toolchains. New report verifier checks original evidence binary identity against the frozen protocol, not against a potentially rebuilt local binary.

```sh
make build guarded novelty transaction isolation predictive auto-revision recursive
OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
python -O -m apexbio.recursive_report --out /tmp/recursive_verified.json
for s in 889001 889002; do
  OMP_NUM_THREADS=1 python -O -m apexbio.recursive_reasoning --seed "$s" --phase dev --out /tmp/dev_$s.json
done
for s in 889011 889012 889013 889014; do
  OMP_NUM_THREADS=1 python -O -m apexbio.recursive_reasoning --seed "$s" --phase test --out /tmp/test_$s.json
done
for s in 889111 889112 889113; do
  OMP_NUM_THREADS=1 python -O -m apexbio.recursive_scaling --seed "$s" --out /tmp/scale_$s.json
done
```

## 5. Next gated milestones

1. Implement two alternating local inference banks with selective, local inhibition/washout instead of `reset_probe`; native state machine must preserve other live assemblies. Test phase errors and graph interference on independently generated graphs. Distinguish learned neural transition from engineered scheduling and visited-state storage.
2. Persist controller state, including frontier, visited mask, budget and uncertainty, with exact resume and crash rollback; do not add live controller to checkpoint before format support. Use an opt-in isolated sandbox until the preservation and coexistence gates pass.
3. Complete 25 historical behavioral regressions with the previous three-hop candidate's new paths active, then repeat for any new continuous candidate. Ensure all old graph weights and masks unchanged and no false activity.
4. Move beyond graph reachability: separate learned relations (not just one adjacency operator), relational composition with unseen relation algebra, uncertain/contradictory observations and independently generated external evaluation. Compare strong symbolic controls on accuracy and computational cost. Do not confuse BFS with learned universal inference.
5. Build and evaluate a genuinely external Russian language benchmark, using disjoint documents and vocabulary from training only. Prioritize measurable language/semantic generalization over additional small synthetic variants. Train continuously from the integrated main state only after appropriate gates pass.

Promotion status: false. All new tests pass, but the engineered episodic reset and software scheduling do not satisfy continuous autonomous cognition. Historical active-candidate regressions and independent language testing are pending. Google Drive and GitHub were not modified.
