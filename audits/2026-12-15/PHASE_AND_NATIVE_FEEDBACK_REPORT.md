# APEX BIO UNIFIED — delayed prediction and native feedback

## Scope

Continuation of the SUPERINTELLIGENCE MASTER PROMPT, stage E. Parent `TRANSACTION_PARENT_2600` is unchanged; manifest SHA-256 `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`. This iteration does not increase the lexical training cursor, does not modify Google Drive or GitHub, and does not integrate the experimental predictors into the large physical state. Rebuilt original and guarded, novelty, transaction, isolation, predictive, auto-revision engines. Fresh stable-engine roundtrip reproduced all four binary payloads exactly and produced deterministic short continuation with zero invalid compartment steps.

## 1. Time-window calibration and paired evaluation

Prior reports showed retained recurrent context at 60/100 ms but a mostly silent conjunction layer. The phase predictor retains the same trained physical graph structure: four contexts, four events, sixteen conjunctions, four output symbols. All 16 transitions of each Latin-square world are taught; tests are new physical configurations/timings, not unseen transition rules. No replay of old context during prediction. Uniform output inhibition before reading and host-scheduled query remain. The current event is stimulated for the whole query window. This changes both temporal opportunity and amount of event drive; it does not independently identify the causal mechanism of the old timing failure.

Development seeds 881001/881002. Exploratory 3/6/10-ms query windows and conductance variants preserved in `evidence/phase`. Candidate selected at 22/24 correct across all three delays on two development seeds. Freeze `frozen.json` before test; baseline query 30 steps, context gain .30, event gain .40; candidate query 60 steps, context gain .25, event gain .40. Each model uses 110 further read steps. New seeds 881011/12/13. Deterministic randomized order, identical pairs in both arms. All 16 context/event pairs at each delay, and 4 balanced pairs per delay for each of six causal-control modes. 360 episodes per arm, 720 total. No test-dependent parameter changes.

| Delay | Baseline exact | Candidate exact | Baseline correct joint | Candidate correct joint |
|---|---:|---:|---:|---:|
| 20 ms | 48/48 | 37/48 | 36/48 | 18/48 |
| 60 ms | 2/48 | 46/48 | 3/48 | 48/48 |
| 100 ms | 7/48 | 44/48 | 8/48 | 47/48 |
| Total | 57/144 | 127/144 | 47/144 | 113/144 |

Both memory pools retain correct context at the final pre-query window in 144/144 intact cases for each arm. No pre-query output spikes in any of 720 trials. Native graph addresses and weights unchanged during evaluation; zero invalid compartment steps. Long-delay exact responses 9/96 -> 90/96. Full-context symbolic lookup would yield 144/144 (all rules taught); no superiority or open-ended generalization claim.

| Control (36 per arm) | Baseline silence | Candidate silence |
|---|---:|---:|
| Cut context | 36 | 34 |
| Cut event | 36 | 35 |
| Cut output | 36 | 36 |
| No context | 36 | 36 |
| No event | 36 | 36 |
| Cut reverse | 34 | 27 |

Candidate non-silent control outputs 12 vs baseline 2, including 9 with reverse cut (residual context possible; not necessarily spurious output in isolation). One cut-event case was even exact. Predeclared promotion criterion at least 44/48 per delay and zero non-silent control outputs fails. Both conditions remain experimental. Need to test phase-independent evidence integration or locally learned inhibition rather than merely widen windows, and randomized non-grid delays. No new linguistic experiment.

## 2. Native forecast/observation comparison

`native/build_auto_revision.py` generates an isolated experimental `deep_auto_revision.cpp` from the prior predictive engine. `f30_capture_forecast` records a unique measured output ensemble (>=8/16 distinct excitatory neurons) with pending measured eligibility. `f30_auto_feedback` compares later observed ensemble activity to this saved forecast; no host-provided error bit or destination index. Learning enable and alpha are still host controls. A unique observation is required, and the prediction path must be disabled before feedback. The previous source-local revision is reused. Match consumes eligibility without modifying weights; ambiguous observation rejects; explicit cancel; duplicate forecast and overwriting eligibility rejected. Saving/loading the graph with a live forecast is prohibited, not a complete serialization protocol. Both timing and experimental outcome are supplied by host. The engine has no proof of temporal provenance of a host-scheduled observation beyond its current activation and link mask; not autonomous error learning in arbitrary environments.

Frozen new seeds 882011, 882012, 882013; paired revision/frozen arms, alpha .9, four sequential direct rule changes each. One pair (882012) aborted in both arms because the unique forecast criterion failed (-3); full raw outputs for that pair were not saved. Logs retained. No retuning or replacement seeds. Only two completed pairs evaluated, 8 changed rules per arm (12 planned); no cherry-picked claim of full test success. Each completed arm also includes one matching observation and one ambiguous observation per change. Threshold is distinct active excitatory neurons in the final 110-step forecast window, not accumulated spike count. All four transitions observed individually; not unseen-rule generalization.

| Metric, completed pairs only | Native revision | Frozen |
|---|---:|---:|
| Baseline correct | 8/8 | 8/8 |
| Native mismatch status correct | 8/8 | 8/8 |
| Changed-rule answer correct | 7/8 | 0/8 |
| All post-update predictions correct | 28/32 | 12/32 |
| Other-rule answers correct vs current environment | 21/24 | 12/24 |
| Other-source exact contact checks | 8/8 | 8/8 |
| Matching feedback unchanged graph | 8/8 | 8/8 |
| Ambiguous feedback rejected unchanged graph | 8/8 | 8/8 |

Other-source weights were compared exactly within physical runner (canonicalized contact records). All completed runs have zero invalid compartment steps; physical behavioral preservation is weaker than weight preservation. The strict forecast criterion and updated output response require additional calibration. A further independent experiment must log *every* rejected forecast rather than aborting the whole run; the present incomplete pair cannot be credited or silently excluded. New controller not accepted. A unique native comparison on direct rules is not yet coupled to the delayed context predictor. No new results on free Russian language or AGI/superintelligence.

## 3. Reproduction

142/142 automatic tests passed under optimized Python (10.599 seconds recorded for the test suite). All ten added tests passed; the full log is `evidence/phase/unit_tests_optimized.log`.

```
make -j2 build guarded novelty transaction isolation predictive auto-revision
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
python -O -m apexbio.phase_report
# Use fresh output paths; test configurations recorded in evidence/phase/frozen.json
python -O -m apexbio.phase_predictor --phase test --seed 881011 --query 60 --gain .25 --event-gain .40 --out /tmp/new_candidate.json
python -O -m apexbio.auto_revision --seed 882011 --arm revision --out /tmp/new_revision.json
```

The report independently recomputes recorded spike classifications, expected targets, coverage and controls. It verifies source/engine/module identities against frozen metadata, not signatures from an external trusted party, and does not reconstruct raw synaptic arrays from the summarized evidence. Historical scripts and artifacts retained. Engine hashes depend on compiler/platform; recorded engine hash is the one used during this run.

## 4. Next gates

1. Calibrate phase-tolerant readout on new development seeds, vary delays continuously, and demand correct readout plus silence with cut context/event/output and no input. Test common recurrent event integration and trainable inhibitory competition. Do not tune on 881011..13 and call it independent.
2. Native error API: retain every rejected/ambiguous episode, distinguish unavailable forecast from mismatch, test randomized feedback timing, ambiguous/source controls and no-reset sequential trials. Connect to delayed joint representation only after direct adaptation is robust. Preserve prior associations by exact contacts AND behavior. Persist/restore or explicitly quiesce pending feedback state.
3. Finish 62 remaining isolation integration cases and repeat 25 historical regressions with new active controllers. Current parent roundtrip is not a new behavioral regression. No promotion until full integration and checkpoint safety.
4. Prioritize genuinely unseen compositions and external deduplicated natural-language evaluation with symbolic/statistical baselines; avoid repeated isolated synthetic tasks as a substitute for real semantic generalization. No new language or general intelligence claim.
