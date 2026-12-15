# APEX BIO UNIFIED — delayed composition and learned inhibitory evidence

## Scope and provenance

Continuation of the superintelligence master prompt, stages D–F. Original parent `APEX_BIO_UNIFIED_PHASE_FEEDBACK.zip`: all 758 entries in its SHA-256 manifest matched both the archive bytes and the recovered local source tree before additions. ZIP CRC check passed. No previous experimental record changed. Physical parent `TRANSACTION_PARENT_2600` remains unchanged; manifest SHA-256 `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`. Fresh stable-engine restore reproduced base, graph, chemistry and bank binaries 4/4 exactly. Short continuation is deterministic, 944 lexical links verified, zero invalid compartment steps. No additional lexical learning, no Google Drive/GitHub changes. This stage uses the existing native engine and adds research modules, not a new physical engine or integrated state.

## 1. Delayed two-stage composition on unseen tuples

`apexbio.delayed_composition` uses 700 model neurons, 5,600 compartments and 9,216 graph contacts per network. Two separate role channels (previous context and current event), each with four possible values. Randomized addresses and two independent learned factor permutations. Four paired training examples per stage, covering each factor value. The recurrent context memory is trained separately. Holdout tuples are excluded from stage 1; their corresponding latent tuples are also excluded from stage 2. No host-provided latent/target labels or replay of the context at inference. The current event is supplied once in a shared query window, and readout is host scheduled. Output is a pair of factors, not a single nonlinear combination. The factors and their separation are engineered, and each individual factor mapping is taught. A symbolic factored model can solve every held-out tuple. This is controlled delayed composition, not discovery of new rules or semantic generalization.

Development seeds 884001 and 884002: gain 2.0, query 60 steps, 8/8 intact and 24/24 controls. These parameters were frozen before testing seeds 884011, 884012, 884013. Randomized delays 187–1016 steps (18.7–101.6 ms model time), around 20, 60 and 100 ms; one delay per held-out pair, not a full crossing of all pairs and delays.

| Mode | Correct / tested |
|---|---:|
| Intact, unseen at both stages | 26/26 |
| Cut context path: only event factor | 26/26 |
| Cut event path: only context factor | 26/26 |
| Cut both second-stage paths: silence | 26/26 |
| No initial context: only event factor | 9/9 |
| No current event: only context factor | 9/9 |
| Total | 122/122 |

No early output spikes, no invalid compartment steps, graph addresses/weights exactly unchanged during evaluation. Three networks, not 122 statistically independent networks. The new module passes the small controlled assay only. Large-network integration, preservation of historic functions with new active paths, nonlinear composition, automatic concept formation and external language evaluation remain untested. Do not promote.

## 2. Learned negative-evidence pathways for timing tolerance

`apexbio.veto_predictor` compares previous conditional association (mode 2) and conditional difference (mode 0) with learned incompatible-context/event inhibitory edges. The latter changes the positive rule too; the paired comparison does not isolate inhibition alone. All 16 world transitions are taught in each arm. 6 ms current-event query, 11 ms read; gain .25 context and .40 event; delays jittered +/-2 ms around 20/60/100 ms. Development seeds 883001 and 883002, inhibitory gain 0, 1, 3, 6. Candidate gain 1 selected as the smallest nonzero among best development ties (23/24 vs 22/24 for mode 0 gain 0). One non-silent dev cut-context case persists. `inhibitory_contacts` counts inhibitory records, including zero weights in the zero-gain development arm; only the gain-1 test arm adds nonzero inhibitory pathways. No post-test parameter tuning.

Full 720-episode paired plan attempted in six parallel processes, hit execution timeout, no complete JSON results available. Blank original logs retained. The balanced subset (four pairs per delay per seed, plus all six causal control modes) and same parameters were explicitly frozen before any completed test reports. Same three test seeds 883011/12/13 and jitter in both arms. This completes 504/720 originally intended episodes; additional 216 not credited. Not an independent repetition of the earlier fixed-delay protocol.

| Delay | Previous mode 2 | Candidate mode 0 + inhibition |
|---|---:|---:|
| ~20 ms | 6/12 | 10/12 |
| ~60 ms | 12/12 | 12/12 |
| ~100 ms | 12/12 | 12/12 |
| Total intact | 30/36 | 34/36 |
| Non-silent controls | 10/216 | 9/216 |
| Early spikes | 0 | 0 |

Control non-silent counts baseline/candidate: context cut 3/3, event cut 1/1, prediction cut 0/0, no context 0/0, no event 1/1, reverse cut 5/4 (residual memory can remain). No graph mutation or invalid dynamics. 17,408 vs 23,552 graph contacts. Partial final jitter window can be under 100 steps; last-window memory classifications not treated as comparable retention measures. Assay criterion >=11/12 each band and no non-silent controls FAILS. Candidate remains experimental. No claim of phase independence. Need source-specific causal isolation, matched mode-0 zero-inhibition control on fresh seeds, and full randomized timing evaluation.

## 3. Reproduction

```
make -j2 build guarded novelty transaction isolation predictive auto-revision
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
python -O -m apexbio.delayed_report
# Fresh output paths, frozen designs in evidence/delayed_composition/frozen.json and evidence/veto/frozen_balanced.json
python -O -m apexbio.delayed_composition --phase test --seed 884011 --gain 2 --query 60 --out /tmp/new_composition.json
python -O -m apexbio.veto_predictor --phase test --subset balanced --seed 883011 --query 60 --gain .25 --event-gain .4 --veto --inhib 1 --out /tmp/new_veto.json
```

The report recomputes all 626 finished trial classifications from stored spike counts, checks frozen coverage, labels, input identities and leakage, validates provenance metadata, and preserves failure outcomes. It is not a cryptographic signature or an independent rerun of all physical simulations. 152/152 automatic tests passed in optimized Python, including 10 new checks. Source hashes and logs stored. Historical 25 behavioral regressions not rerun this stage. Main state 2600 not advanced or altered.

## 4. Next scientific gates

1. Nonseparable transfer: learn reusable transformations in distinct tasks, compose them in new order and test a single downstream decision depending jointly on both inputs. Include lookup, factorized symbolic, shuffled teacher, and equal-capacity statistical controls. Keep input roles fixed only as an explicit inductive bias; then test induced representations.
2. Improve causal timing: independent negative-evidence ablation, fixed exposure duration with variable phase, integrate physical evidence across time and gate readout only if both independent paths causally contribute; require zero unintended outputs on held-out controls. Avoid selecting threshold on test cases.
3. Native feedback: record every unavailable forecast, resolve ambiguous readouts and integrate feedback into a delayed compositional task; preserve both unrelated weights and behavior, and support safe snapshots or explicit quiescence.
4. Complete remaining 62/64 isolation integration cases and all 25 historical regressions on active new mechanisms. No experimental topology installed in stable parent until all gates pass.
5. External deduplicated language benchmark, novel compositional relations, uncertainty and sequential learning without forgetting. Do not conflate a controlled synthetic transfer task with free language, AGI or superintelligence.
