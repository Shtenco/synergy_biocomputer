# APEX BIO UNIFIED - nonlinear compositional reasoning

## Scope and status

This stage extends the exact DELAYED COMPOSITION source archive, not a fresh independent project. The parent state 2600 (manifest SHA-256 `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`) remains unchanged. All 815 previous manifest entries matched before adding the README update. Rebuilt native engine: `6f056e0cf5ea8618c49a22c0091fb36ad68d900eaf0972b5127433893aa3c419`. Native source unchanged. New experiments run the original C++ biophysical solver, with 700 modeled neurons, 35 ensembles, eight compartments per neuron, 0.1 ms integration step. They are separate physical graphs, not large-network deployments.

## Synthetic task

The 4 x 4 surface symbol pairs are all absent from training. Each context and event symbol is independently mapped to one of two classes; class labels, topology and class supervision are engineered. The memory bank is trained to retain the context. Four class-pair demonstrations teach the nonlinear relation (exclusive OR with randomized output labels). At inference the host supplies the initial context, waits a fixed, jittered delay near 20/60/100 ms, then supplies the event. The host does not replay the context, select classes or provide the answer. The host opens common read paths and applies common output inhibition before the read phase. Decisions use the unmodified threshold of four output spikes per ensemble. Multiple selected ensembles are ambiguous and are not counted as correct.

Development seeds 885001 and 885002, candidates 0, 1 and 2, scores 63/72, 72/72 and 45/72 across all controls and predictions. Frozen candidate 1: context map gain 0.85, event map gain 1.15, class-joint gains 0.35 and 0.40 (per pair, consolidation multiplies by two), output gain 2.0, query 60 steps, read tail 110 steps. No test tuning. Test seeds 885011-885013. All 16 surface pairs per test seed, distributed across three delays, plus all seven causal controls for four prespecified pairs per seed. This is not full factorial coverage across every delay and every ablation.

- Intact: 48/48; delay bands: 18/18, 15/15, 15/15.
- Causal controls: 84/84, with strict zero output spikes in all 84.
- Intermediate context and event class: 48/48 each; joint class unambiguous at threshold in 42/48. Do not equate perfect final classification with perfect internal representation.
- Early output: zero in all 132 trials; unchanged exported graph weights; zero invalid compartment steps.

The oracle additive threshold classifier `s[a]+t[b] > 0` cannot exceed 36/48 on this design. For a given ordering of the four row scores each column can only select a suffix. The baseline enumerates all 24 row permutations and all five suffix thresholds per column, using held-out labels to obtain an upper bound, not a trained predictor. The symbolic factorized learner uses the same class assignments and four observed class relations and obtains 48/48; majority control 24/48. The physical mechanism is nonlinear relative to the restricted additive comparator, not superior to general symbolic algorithms or modern neural networks.

## Russian agreement transfer

Three fresh sets of regular noun/adjective forms, 12 noun-adjective surface pairs per set. Each word has two observed ordered forms. A longest-common-prefix decomposition derives the ordered suffix signature and groups equal signatures (Python). Neither grammatical gender nor a class number is supplied in the observations. Two classes per domain emerge within the limited regular dataset; the algorithm explicitly requires two classes for this assay. Four independently labelled anchor pairs provide all class-pair relation labels, and the remaining 12 pairs are withheld. Four fresh word observations per domain are used in training the class maps. This is not learning unknown lexemes from unrestricted text; paired forms and four acceptance labels are supervision. The host performs signature induction and rendering of symbol labels; physical links perform delayed class composition and output selection. All physical parameters are unchanged from the synthetic calibration; the language demonstration and all three test lexicons are disjoint. Words and physical configurations differ from the synthetic task, while the relation family remains the same.

- 33/36 unseen noun-adjective pairs (11/12 on each fresh set), 9/12 near 20 ms, 12/12 near 60 ms, 12/12 near 100 ms.
- All 36 context and event classes correctly selected at the defined threshold; joint 31/36. All three errors are ambiguous outputs (both output ensembles cross threshold), not incorrect unique answers. Examples in the raw logs: kran/tselyi, vagon/dobraya, most/polnyi. The exact Russian spellings and raw counts are in the JSON records.
- 82/84 causal controls at threshold, but only 78/84 strict zero spike outputs. Both above-threshold failures occur in seed 886011 on the same pair when the context map or context-joint path is cut. Zero early output. All weights unchanged; zero invalid physical steps.
- Oracle additive ceiling 27/36; symbolic factorized control 36/36; majority control 18/36.
- Language admission criterion failed. No automatic promotion or parameter tuning on the test outcomes.

## Reproducibility

From the repository root (Linux x86-64, Python with NumPy, g++ and OpenMP):

```sh
make build
# Set --out to a NEW location; existing evidence is immutable.
python -m apexbio.nonlinear_relation --seed 885011 --phase test --candidate 1 --out /tmp/nonlinear_885011.json
python -O -m apexbio.induced_relation --seed 886011 --out /tmp/induced_886011.json
python -O -m apexbio.nonlinear_report
python -O -m apexbio.nonlinear_baselines
make -j 4 guarded novelty transaction isolation predictive auto-revision
python -O -m unittest discover -s tests -v
```

Plans, frozen parameters, complete spike-count records, calibration candidates, logs and independently recomputed summaries are in `evidence/nonlinear/`. `nonlinear_report` checks the recorded results and rejects omissions, duplicated trials, forged labels and altered configurations; it does not independently rerun the solver. The unit suite includes historical regression-report checks and native ABI tests; these are not equivalent to new physical replay of the 25 historical behavioral trials. The 2600 snapshot was independently restored and saved with four byte-identical native files, 944 lexical links verified, deterministic short continuation. No GitHub or Drive mutation. The previously incomplete integration plan and 25 historical behavior tests with new active contours remain open. No claim of language fluency, general intelligence or superintelligence.

## Next gate

1. Diagnose the 6 synthetic ambiguous joint activations and 5 language joint errors without fitting the frozen test sets. Calibrate a new class-competition circuit on different development seeds; test completely fresh seeds and lexicons. Require unambiguous joint and output states, strict-zero negative controls, and each of the three delay bands to pass.
2. Separate stable representation from phase-dependent spikes, e.g. a common synchronization/competition circuit that does not receive the correct class. Verify by causal ablation and matched control with identical excitatory weights.
3. Generalize to more than two learned classes and multiple separately learned nonlinear relations with unknown relation labels. Learn from raw sentence co-occurrence, then test unseen lexemes and constructions on a fixed external corpus; compare to count, symbolic and neural controls.
4. Only after passing a stronger generalization gate, deploy in a separate large-network candidate via audited reserved ensemble allocation and compare all prior contacts byte-for-byte. Run the full historical 25 behavioral cases with the new circuit active and the full causal integration plan; preserve state 2600 as rollback. Avoid increasing the cursor or number of versions in lieu of demonstrated capabilities.
