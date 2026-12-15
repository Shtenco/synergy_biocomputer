# APEX BIO — PERSISTENT COGNITIVE ENGINE

## Scope and evidence

Parent: UNIFIED SELF-REFERENTIAL (1040/1040 source-manifest entries verified before modifications). The new native `persistent41` derives from `self_history40`, using the same trained graph and physical history operator. The prior implementation is unchanged. The main and RULES CANDIDATE checkpoints at cursor 2600 are unchanged; all five manifest payloads in each archive were independently hash checked. No additional corpus training, large-network deployment, historical behavioral regression with the new controller, or external-language test was performed.

## Mechanism

At a completed hop boundary (after history write and read), `persistent41` records a bounded integer session vector: magic, status (5 means suspended), physical cue origin, cumulative hop count, repeats, scheduled count, simulation clock and original budget; then one preceding history consistency witness and the current frontier. The absolute hop parity determines the active operator. The controller reads the physical history for decisions; it does not maintain a growing digital visited set as a fallback. The preceding sample is used to detect memory failure. The native graph, base, chemistry and bank payloads are saved using existing routines. The new session JSON binds the design, domains, link mask, reset counter, exact configuration, weight hash, threads and session vector. A separate manifest binds payload SHA-256, native binary SHA-256, generated wrapper and continuous base source SHA-256. The manifest pin must be trusted independently. This is an experimental hybrid controller, not an independently learned cognitive process.

A checkpoint is staged in a temporary sibling directory, validated, files/directories fsynced and renamed to a new destination. It assumes a single writer and trusted local storage; concurrent adversarial file changes, power-failure tests, malicious pin replacement and arbitrary hostile native files are not covered. Fresh process initialization reconstructs only structural link descriptors, then loads four files, restores domain and reset metadata, verifies clock/mask/weights and performs a byte-exact four-file roundtrip before any continuation. No cue replay, new teacher demonstrations, global reset or additional simulated time occurs during restoration. Only safe completed-hop suspension is supported, not arbitrary interruption inside a physical hop. Terminal/budget-exhausted sessions cannot be resumed using this interface. Experimental driver is scoped to frozen intact graph scenarios, Linux x86-64, same compiled binary and single simulation thread.

## Actual experiments

The three graph configurations were already used in SELF-REFERENTIAL; the suspension protocol and fresh-process runs are new, not unseen graph seeds. Six cases were fixed before the first run. Each baseline trains and stimulates once, runs to a chosen boundary, saves a checkpoint, and completes in the same process. A second fresh worker loads that checkpoint without teaching or cue injection and continues. Three additional monolithic runs never suspend. A double-restart test starts again at the first boundary, advances one hop, writes a second checkpoint and resumes in yet another process. All recorded results were independently checked against a graph oracle and raw thresholded impulse traces using `apexbio.persistent_report`.

| Case | Split | Total hops | Resumed hops | Physical state roundtrip | Final file equality |
|---|---:|---:|---:|---:|---:|
| linear_odd | 1 | 8 | 7 | 4/4 | 4/4 |
| linear_even | 4 | 8 | 4 | 4/4 | 4/4 |
| cycle_odd | 1 | 5 | 4 | 4/4 | 4/4 |
| cycle_even | 2 | 5 | 3 | 4/4 | 4/4 |
| merge_odd | 3 | 6 | 3 | 4/4 | 4/4 |
| merge_even | 2 | 6 | 4 | 4/4 | 4/4 |
| Total | | 38 | 25 | 24/24 | 24/24 |

All six continuations match their baseline exactly in raw count vectors, physical history, selected frontier, next frontier, context/witness spikes, clock, mask, reset counter, final session state, native summary and final physical file hashes. All 38 measured hop windows retain both original context and independent memory (including all 25 resumed windows). Three monolithic runs match the stitched traces and final states exactly. In the double restart, both restoration roundtrips and the final state match, and the stitched seven-step continuation is identical to the baseline. There are no global resets within reasoning, no invalid compartment steps in completed trials and no changes to graph weights within inference. Each experimental network has 1300 modeled cells and 10400 compartments. Checkpoint sizes around 6.78 MB uncompressed. The measured duration of the longest main reasoning sequence is 216 ms, plus initial 10 ms read; this is model time, not wall-clock duration.

## Fault controls and engineering checks

Nine corrupted or incompatible real checkpoints rejected in fresh processes without publishing final output: wrong external pin, flipped base byte, missing graph, extra file, incompatible binary, wrong domain map, wrong simulation clock (re-pinned), truncated physical base file (re-pinned), and terminal state (re-pinned). Re-pinning tests simulate a trusted but erroneous writer, not resistance to an attacker who controls the trust anchor. Native base parser rejects the truncated file; wrong clock fails after restore and the worker is discarded. The test does not establish security against arbitrary adversarial binary input. In addition to the 247 historical engineering tests, 17 new tests passed (264/264 total, Python -O). The new C++ library was compiled locally; eleven unchanged previous libraries were reused only after source byte comparisons; their identities are recorded. The full previous source is preserved except Makefile and README updates. No external third-party replication claimed.

## Reproduce

Linux x86-64, C++17/OpenMP, Python and NumPy. From repository root:

```sh
make persistent
python -O tools/run_persistent_suite.py --out /tmp/apex-persistent-new
python -O -m apexbio.persistent_report --folder /tmp/apex-persistent-new --out /tmp/apex-persistent-verified.json
make build guarded novelty transaction isolation predictive auto-revision recursive continuous history self-history persistent
OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
```

The frozen evidence is `evidence/persistent_reasoning/`. The report verifier is a reanalysis of recorded physical measurements, not an independent physical rerun. The separate checkpoint bundle contains the seven suspended checkpoints and the exact Linux native binary used in the runs (the source archive does not contain compiled libraries); install it into `native/deep_persistent.so` only if compatible and verified, or reproduce new checkpoints with your own build. Manifest pins are in baseline/suspend2 JSON files and the bundle index; keep them independently trusted. New compiler builds may yield different binary hashes and must create their own checkpoints. Example: unzip checkpoint bundle into a separate directory, set a case folder to the directory containing `checkpoint/`, then run `python -O -m apexbio.persistent_reasoning resume --case linear_odd --out CASE_FOLDER --pin PIN_FROM_BASELINE_JSON`. The destination must not already contain `resumed_final/`. Use the supplied binary only in a matching environment, otherwise run the source reproduction command.

## Next acceptance gates

1. True mid-hop persistence with pending write states; fault injection and repeated recovery with separate writer lock, atomic no-overwrite publication and end-to-end rollback. Restore across process termination is verified only at hop boundaries; machine power loss is not tested.
2. Ordered/typed inference provenance and revisable hypotheses, not merely a set of visited nodes. Introduce confidence, contradictory evidence and learned physical selection; evaluate independent tasks and strong symbolic baselines.
3. Integrate resource-bounded controller into the full 62700-cell candidate, remove small-network restrictions only after topology checks, protect existing contacts and repeat all 25 historical behaviors with active new paths. Complete the outstanding isolation integration plan.
4. Return to meaningful Russian language and reasoning generalization using external paragraph-disjoint corpus; preserve reproducible model snapshots; compare with strong non-neural and neural controls. No claim of AGI or superintelligence.

Promotion: FALSE. The new capability is exact experimental continuation of an unfinished hybrid inference process in a fresh OS process. No biological consciousness, autonomous general thinking, or intelligence superiority is established.
