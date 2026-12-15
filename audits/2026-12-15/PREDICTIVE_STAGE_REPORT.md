# APEX BIO UNIFIED — predictive learning (stage E, parent 2600)

## Status and reproducibility

Parent `TRANSACTION_PARENT_2600`, pinned manifest `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`, unchanged. Base solver rebuilt from source. Fresh roundtrip: all four physical files reproduced exactly; short continuation deterministic; zero invalid compartment steps. Source packages preserved. No Google Drive/GitHub changes, no new main checkpoint. 132/132 automatic tests passed under `python -O`.

## A. Prediction from delayed physical context

`apexbio/predictive_world.py`: 800 modeled cells (6400 compartments), 40 groups; four engineered contexts, four current event labels, 16 conjunctions, four predicted symbols. Recurrence learns memory, F30 measured pre/post activity trains context/event-to-joint and joint-to-observation paths. All 16 transitions of each Latin-square world are taught. Randomized physical addresses and labels. The old context cue is not replayed when predicting; the current event is the only new content input. Uniform external output inhibition during cue/hold and engineering-defined query timing remain. Predictions do not receive the future target.

Initial symmetric/long-window trial failed (0/16 exact, multiple activations). Calibration explored source gains and shortened the common query window, then added uniform pre-read inhibition. Both selected settings passed two development seeds at 20 ms. Frozen parameters: context gain .30, event gain .40, 30-step query, 110-step read continuation. Three fresh seeds 879011, 879012, 879013; 16 pairs x 3 delays x 7 modes per seed. 1008 episodes. The 60/100 ms delays are held-out timing conditions, not held-out transition rules.

| Model-time delay | Exact | Silence | Memory correct | Joint exact |
|---|---:|---:|---:|---:|
| 20 ms | 47/48 | 0/48 | 48/48 | 36/48 |
| 60 ms | 4/48 | 44/48 | 48/48 | 5/48 |
| 100 ms | 4/48 | 44/48 | 48/48 | 6/48 |
| Total | 55/144 | 88/144 | 144/144 | 47/144 |

One additional intact result was non-silent but wrong/ambiguous (55 correct, 88 silent, 1 remaining). All 1008 episodes had no early output and no invalid physical steps; weights unchanged. Cut context path 1/144 exact, 142/144 silent; cut event 0/144, 144/144 silent; cut prediction 0/144, 144/144 silent; no context 0/144, 144/144 silent; no event 0/144, 144/144 silent; cut reverse 6/144, 137/144 silent. Reverse-cut residual recall is not zero. Symbolic event-only fixed-label tie 36/144; fully contextual lookup 144/144. The physical predictor is not a replacement for the symbolic control. High 20 ms accuracy does not prove robust prediction at longer delays, unseen rules, or semantic understanding. Likely query timing/receptor or phase sensitivity; causal origin of the long-delay failure remains unverified. No production promotion.

Evidence: `evidence/predictive/frozen.json`, `test_8790*.json`, `verified.json`; dev variants preserved in the same folder. `predictive_report.py` recomputes coverage, counts, targets, early output, aggregate results, memory and joint accuracy.

## B. Measured local revision after prediction error

`native/build_predictive.py` produces `deep_predictive.cpp` without modifying `deep.cpp`. `f30_revise_post` accepts a pending measured F30 presynaptic trace, one unambiguous measured postsynaptic observation, bounded alpha and external error bit. It revises only the eligible source row; there is no destination label parameter. Mode-1 consolidation regenerates that learned path. This is an engineering associative rule, not native end-to-end error inference or self-directed learning. The native `p.y` statistic is not revised; only consolidation mode 1 is validated. No claim of support for mode 0 or arbitrary links. Initial 240-cell attempt was rejected before simulation (native cells must be divisible by 100); frozen final test size 300, no successful trial was used to change the configuration.

Six paired seeds 880011..880016, frozen alpha .9. Four direct transitions change sequentially per seed. Forecast is measured before actual next observation; host computes mismatch against the observed environment outcome. Frozen control receives the same observations without revision. Both arms use the same initial maps and physical addresses. After each update all four rules are predicted again. The other three source populations' exported contact addresses and weights are compared exactly (sorted records, because rebuilding link can alter order). No new contact count. No invalid physical steps.

| Metric | Revision | Frozen |
|---|---:|---:|
| Baseline correct | 24/24 | 24/24 |
| Changed rule immediately corrected | 24/24 | 0/24 |
| Post-update predictions (all rules) | 96/96 | 36/96 |
| Other rule responses unchanged at each update | 72/72 | 72/72 |
| Other-source graph equality checks | 24/24 | 24/24 |
| Final new rules correct | 24/24 | 0/24 |

Note: frozen control's 36/96 is from transitions not yet changed at each stage; it is not adaptation. All test rules individually observed after a prediction. This is source-local adaptation on direct associations, not held-out rule generalization, not online hidden-context adaptation, not a proof against catastrophic forgetting in general. Error is supplied by host; next stage should compute error physically. Invalid argument and ambiguous source tests reject the update without changing graph. Evidence `revision_frozen.json`, `revision_*.json`, `frozen_880*.json`, `revision_verified.json`. The report validates pair identity, observation, mismatch bit, preserved outputs, and aggregate measures; weights equality is measured within native runner, not independently reconstructed from full arrays in reports.

## C. Isolation integration

Rebuilt `deep_isolation.so` hash matches frozen isolation report exactly. New large-network case 16, 2 ms candidate: correct previous memory, begin=1, commit=0, abort=1, active=0, early spikes=0, invalid steps=0; unchanged 629184 historical contacts, 7168 temporary contacts. Combined integration coverage 2/64 (8 ms case 15 and 2 ms case 16). Remaining 62 cases not run. Historical 25 regressions not rerun this turn; prior 2600 results apply to unchanged parent, not active predictive/transaction controller. New revision engine and hidden-context prediction remain separate small-network experiments; not integrated into physical checkpoint.

## D. Reproduce

```
make -j2 build guarded novelty transaction isolation predictive
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
python -O -m apexbio.predictive_report
python -O -m apexbio.revision_report
python -O -m apexbio.isolation_report
python -O -m apexbio.predictive_world --phase test --seed 879011 --gain .30 --event-gain .40 --out /new/path/prediction.json
python -O -m apexbio.predictive_revision --seed 880011 --arm revision --out /new/path/revision.json
python -O -m apexbio.predictive_revision --seed 880011 --arm frozen --out /new/path/frozen.json
```

## E. Next gates (MASTER_PROMPT.md remains governing program)

1. Phase-insensitive physical context read: calibrate on distinct dev seeds with ALL three delays; fixed-length read window vs sampled phase; separate memory failure, joint failure and output failure. Predefine success and compare to frozen controls. Do not tune on 879011..13 and call it independent. Use fresh test seeds and randomized delay.
2. Connect measured eligibility and physically generated prediction error to delayed context model; protect immutable learned sources, reject ambiguous observations; test rule changes, distractors, no-reset sequential episodes and genuinely unseen compositions. Evaluate against a full symbolic and statistical control. Do not equate local correction with world understanding.
3. Complete isolation integration and controller persistence; no promotion of active transaction until safe checkpoint ABI or documented safe quiescent stop. Validate full 25 historical functions with active new modes.
4. External frozen natural-language corpus with deduplication and byte/word baselines; assess transfer and actual free speech. No claim of superintelligence, AGI, or new language improvement from current synthetic experiments.
