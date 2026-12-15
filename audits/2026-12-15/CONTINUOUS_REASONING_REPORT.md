# APEX BIO — CONTINUOUS COGNITIVE REASONING

Research iteration, 2026-12-15. Parent: UNIFIED RECURSIVE REASONING. Goal: replace destructive per-hop dynamic reset with continuous computation, preserve concurrent working memories, and test a cumulative physical copy of intermediate conclusions. This is an engineering experiment on small simulated networks, not evidence of AGI or superintelligence.

## 1. Implementation

The original solver `native/deep.cpp` is unchanged. `native/build_continuous.py` derives an experimental solver with a reset counter and selective inbound background-chemical isolation by group domain. Learned synaptic paths and other active assemblies remain enabled. `native/deep_continuous.cpp` implements `continuous38`; the two learned operators are trained on the same directed edges, alternately mapping between disjoint inference banks. Before each hop both computation banks receive a short, local inhibitory current; non-frontier source groups remain inhibited during the pulse/tail. No global reset occurs inside the continuous controller. A matched destructive control runs the identical protocol, except that reset_probe/f27_reset are called before each hop. Initial training and independent trials still use global resets at their boundaries. This is continuous *within* each episode. The controller re-encodes the observed frontier, maintains a software visited set and decides when to stop. It does not inspect the taught adjacency graph to calculate the next frontier. The two operators are physically learned using source/teacher spikes. It is not an autonomous learned inference algorithm.

The principal cue and an independently chosen binary witness are stored in separate active recurrent networks; neither is re-presented during inference. Memory protection blocks external background local chemical synapses entering the respective protected domains, not learned graph connections. Memory readouts are summed excitatory spikes in the relevant B assemblies, threshold 4. The native time trace and reset counter cover every hop. The mask is restored on normal return and no training takes place during evaluation. This experimental ABI is explicitly restricted to <=2000 cells, not a loader for the principal model. It has no validated persistence format for live controller state, and does not offer transactional rollback after every possible runtime failure.

Calibration retained in evidence: a strong washout (10 ms, clamp 30, gain 2) gave 3/11 on seed 890001; a soft washout (5 ms, clamp 5, gain 2) gave 11/11 on that seed and 10/11 on seed 890002 without domain isolation. The latter produced a false cue when only the witness was stimulated. With the frozen soft protocol and selective isolation, both calibration seeds passed 22/22. Additional gain-4 calibration files retained. The pre-isolation development files reflect earlier code revisions and are diagnostic, not final-protocol reruns. The final protocol was frozen before new test seeds 890011–890014. No parameters changed after independent tests. Graph motifs include a chain, a branch/merge with cycle, a disconnected cyclic graph, and a 12-node chain; related motifs occur in development, so this is not blind extrapolation to arbitrary graphs. Two 20/100 ms cue delays plus 60 ms controls. Per-hop schedule: 5 ms wash, 3 ms pulse, 6 ms tail. Time is model time, not wall-clock runtime.

## 2. Matched independent comparison

| Metric | Reset-free | Per-hop global reset |
|---|---:|---:|
| Exact episodes (44 main, 12 controls per variant) | 56/56 | 56/56 |
| Strict raw transitions | 229/229 | 229/229 |
| Initial cue | 56/56 | 56/56 |
| Both memories and final read correct | 56/56 | 4/56 |
| Both memories preserved among episodes with >=1 hop | 52/52 | 0/52 |
| Context windows correct | 229/229 | 0/229 |
| Witness windows correct | 229/229 | 0/229 |
| Global resets inside inference | 0 | 229 |
| Max novel depth | 11 | 11 |
| Maximum controller interval | 178 ms | 178 ms |
| Budget-limited results explicitly incomplete | 4/4 | 4/4 |

The four reset-control episodes with both memories preserved have no cue and execute no hop. The baseline is a matched ablation of the new two-bank worker, not a rerun of the earlier single-operator recursive37 implementation. Both variants have identical trained graph-weight digests for each seed. Inference correctness is unchanged, but memory preservation differs. The 229 windows each sum three measured subwindows per hop; they do not certify membrane/ensemble activity at every instant. The Boolean-matrix oracle and complete measured raw sets match in both variants. A symbolic graph traversal remains an exact baseline; no general intelligence or compute advantage is claimed.

## 3. Physical intermediate-conclusion history

`native/build_history.py` derives `history39` from the frozen worker; `apexbio.physical_history` runs a separate 1300-cell assay. A pair of recurrent ensembles is allocated to each of 8 possible conclusions and each pair is independently protected from inbound background chemical signals from other domains. Both directions of each pair are taught with the same physical demonstration method, producing 4096 learned history contacts. After a measured hop, only newly reached nodes receive a 3 ms stimulation of the corresponding history A group; history B is measured after a further 10 ms, while inference banks are locally inhibited. Previously stored entries are not refreshed. The 10 ms final probe has no cue replay. The controller still maintains software `seen`; physical history is a redundant, independently measured copy, not yet a causal input to the scheduling algorithm. The history contains cumulative membership, not an ordered trace, timestamps, provenance, or arbitrary hypotheses. A separate native reset-free worker is used, not the principal physical snapshot.

One calibration seed 891001 passed 8/8; then the protocol was frozen for seeds 891011–891013 (chain, branching/cyclic, disconnected cyclic), without retuning. All 24 test episodes pass, including three cut-history controls, three no-cue controls, three cut-inference controls and three budget controls. The ordinary inference still succeeds when history links are cut. At every history observation window the measured set matches the expected cumulative set from the independently validated physical trace; cut-history windows require silence. Counts of earlier entries are repeated observations, not independent concepts.

| Metric | Result |
|---|---:|
| Exact complete episodes incl. history, context, witness and final probe | 24/24 |
| Strict raw inference steps | 80/80 |
| History-set observation windows | 80/80 |
| Previously stored entry observations retained | 148/148 |
| Newly written entries detected | 52/52 |
| History link cut: no entries at threshold | 19/19 windows (3 episodes) |
| Max history-worker inference depth | 7 |
| Max controller interval | 226 ms model time |
| Global resets inside inference | 0 |

The separate pulse-history report validates all teacher records, frozen trial identities, masks, reset counts, clock intervals, measured memories and the independent oracle. The aggregate total for new frozen test episodes is 112 matched comparison trials plus 24 history trials = 136; calibration excluded. Continuous variants executed 309 transition steps with no global reset. Reset-control variant executed 229. No invalid compartment steps were reported in completed runs. All assessment graph weights remained exact according to native export comparisons. Recorded evidence is reproducible, but a separate third-party run is not performed here.

## 4. Regression and provenance

The previous package's 952 manifest entries were verified before changes. Historical source code and evidence retained; Makefile expanded, README appended. All 233 distinct automatic tests passed in optimized Python: previous 211, 12 continuous-report checks, 10 history-report checks. The initial all-in-one build/test command reached the execution timeout after compilation and some tests; the entire test suite was completed in five named groups (55,36,35,35,62) plus history group (10). The complete logs are included. The old and experimental libraries are separate. Both immutable 2600 checkpoint archives were rechecked against their embedded manifests (5/5 files each, including steps.json) and pinned manifest hashes. No new native roundtrip was executed on those large checkpoints in this iteration; the preceding recursive stage's 4/4 roundtrips per snapshot are historical results. Principal: 629184 graph contacts, 247232 protected cognitive contacts; prior opt-in rule candidate: 631488 and 249536, respectively. Both: 62700 modeled cells, 501600 compartments, cursor 2600. No update to the principal checkpoint, no training past 2600, no Google Drive/GitHub changes. No new historical behavioral or language regression. The opt-in continuous/history mechanisms are not deployed to the large network.

## 5. Reproduction

Extract source archive into a fresh directory, install pinned requirements, run from source root (Linux x86-64, g++/C++17/OpenMP). One native instance per process. Fresh output filenames required. The solver generated sources are provided; Make rebuilds them from original inputs. Rebuilt binary hashes may differ by toolchain; the evidence validators compare recorded identities to the frozen protocol, not a fresh binary.

```sh
make build guarded novelty transaction isolation predictive auto-revision recursive continuous history
OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
python -O -m apexbio.continuous_report --out /tmp/continuous_verified.json
python -O -m apexbio.history_report --out /tmp/history_verified.json
for s in 890001 890002; do
  OMP_NUM_THREADS=1 python -O -m apexbio.continuous_reasoning --seed "$s" --out /tmp/dev_$s.json
done
for s in 890011 890012 890013 890014; do
  OMP_NUM_THREADS=1 python -O -m apexbio.continuous_reasoning --seed "$s" --out /tmp/live_$s.json
  OMP_NUM_THREADS=1 python -O -m apexbio.continuous_reasoning --seed "$s" --reset-each --out /tmp/reset_$s.json
done
for s in 891001 891011 891012 891013; do
  OMP_NUM_THREADS=1 python -O -m apexbio.physical_history --seed "$s" --out /tmp/history_$s.json
done
```

## 6. Next gates

1. Make the physical history a causal input to future traversal: remove the software visited-set dependency and prove behavior changes on targeted history lesions (not merely disappearance of a diagnostic copy). Keep budget and independent safety controls. Preserve representation of order and provenance, not just a set. Handle contradictory and uncertain evidence without false completion.
2. Add serializable per-controller memory-domain configuration, physical state, frontier, epoch, pending writes and budget; test exact resume, transactional rollback and corruption detection. Do not promote until mid-thought resume works and no global reset is needed.
3. Integrate into the large candidate only after bounded worker robustness and ABI validation, with exact preservation of historical learned contacts and all 25 historical active-candidate regressions. Complete outstanding isolation stress tests. Protect all previously stored state, not only two test memories.
4. Evaluate reasoning over distinct learned relations, unseen relation composition, probabilistic evidence and an independently generated external Russian language benchmark. Continue language training from verified integrated main state after gates. Accuracy, sample efficiency, latency, memory and compute compared with strong conventional baselines. Do not equate graph reachability with general intelligence.

Promotion remains FALSE. This stage demonstrates reset-free physical transitions and concurrent memory retention in a finite benchmark, plus a physical cumulative record of intermediate conclusions. It does not solve continuous self-directed cognition or free language generation.
