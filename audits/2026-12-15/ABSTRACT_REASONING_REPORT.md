# APEX BIO UNIFIED - self-organizing abstract reasoning (controlled assay)

## Scope

Continues the exact NONLINEAR REASONING source archive. All 857 previous manifest entries checked before updating README. Native C++ source and base solver unchanged; rebuilt base engine SHA-256 `6f056e0cf5ea8618c49a22c0091fb36ad68d900eaf0972b5127433893aa3c419`. The principal 2600 checkpoint is unchanged, manifest pin `eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787`. A fresh load and save verified all four binary payloads, 944 lexical link addresses, and repeated short continuation. No GitHub or Drive mutation.

## Protocol

`apexbio.abstract_reasoning` uses a synthetic anonymous grammar: 48 shuffled three-token lines, two domains of six surface tokens. The generator gives tokens of the same hidden class identical normalized distributions over adjacent token pairs. The induction procedure groups equal normalized context histograms, without a class-count parameter, hidden class IDs, relation labels or evaluator data. It discovers three classes in each domain in all configurations. This is a deliberately easy distributional clustering task. The test harness supplies the domain vocabulary and later requires three classes for its fixed physical layout; it does not yet learn arbitrary topology or handle noisy natural language. All 12 surface symbols are observed in raw data and then participate in class-map training. The test does not hold out entire lexemes from class induction.

Nine anchor symbol pairs cover the nine induced class combinations. Each anchor pair is observed for two binary relations: equivalence and a directed cyclic relation; output labels are randomly assigned. Eighteen outcome observations in total. At evaluation, 18 of the other 27 surface pairs per configuration are used with both relation IDs, including all nine pairs composed exclusively of nonanchor symbols. None of these evaluation pairs appears in the relation observations. All class-pair rules are observed, so this is compositional transfer of learned relationships, not discovery of unseen class-pair rules. The relation ID opens the corresponding common output path; it does not supply a class or answer. Inference receives the context once and subsequently the event after a jittered delay around 20, 60 or 100 ms. Python provides uniform read timing and pre-read inhibition. Recurrence, class maps, class-pair composition and output selection use actual modeled spikes in the native solver. There are 1,000 modeled neurons, 8,000 compartments, 50 ensembles, 26,688 graph contacts in each competition-equipped graph. A fixed symmetric lateral inhibitory circuit acts on the nine joint ensembles, through local excitatory-to-inhibitory relays. It is not itself a learned attention policy. The ablation disables just this link in an independently reconstructed graph with the same seed and all training parameters. Within every run the exported indices and weights are exactly unchanged. Cross-run weight hashes were not recorded, so identical cross-run weights are an intended controlled construction, not a separately proven byte-for-byte fact.

## Development and frozen evaluation

Development seeds 887001, 887002. Candidate gains 0, 2, 8; success across 40 dev trials: 35/40, 38/40, 38/40. Frozen candidate 1 (gain 2, tie favors weaker inhibition). Two test-only batch attempts timed out without complete results and are excluded. Each of the six final runs subsequently completed sequentially. The exact frozen plan, parameters and hashes are in `evidence/abstract/frozen.json`; all final trials have raw spike-count vectors, memory windows, target labels, controls and unchanged-weight evidence. Test seeds 887011, 887012, 887013. 234 trials per arm (108 predictions + 126 controls), 468 total test trials, 120 completed dev trials. Each test seed has 36 predictions, 42 controls. Not full factorial coverage of every pair, delay and control.

## Results

| Metric | Competition off | Competition on |
|---|---:|---:|
| Correct held-out relation predictions | 102/108 | 104/108 |
| Unique correct intermediate joint | 94/108 | 102/108 |
| Correct context class | 108/108 | 108/108 |
| Correct event class | 108/108 | 108/108 |
| Both symbols nonanchors | 50/54 | 54/54 |
| Strict-zero output in causal controls | 126/126 | 126/126 |
| Ambiguous outputs | 6/108 | 0/108 |
| Silent outputs on intact trials | 0/108 | 4/108 |
| Any early output | 0/234 | 0/234 |
| Any unselected relation output | 0/234 | 0/234 |
| 20 ms band | 30/36 | 32/36 |
| 60 ms band | 36/36 | 36/36 |
| 100 ms band | 36/36 | 36/36 |

On each of the two relation tasks the competition arm obtains 52/54 vs 51/54. The paired analysis finds 5 predictions improved, 3 worsened, 100 unchanged; 10 joint representations improved and 2 worsened. The third seed declines from 36/36 to 34/36. The competition arm turns several ambiguous readouts into silence instead of resolving all of them. All four remaining prediction errors are silent readouts near 20 ms, on two underlying symbol pairs (each tested with both relations). On those pairs the intended joint ensemble counts only 2 and 1 respectively, below threshold 4. Class maps are correct at threshold. This suggests overinhibition and/or phase mismatch at the joint readout; causal attribution beyond the matched link ablation requires further testing. There is no claim of statistical generality from three seeds.

The symbolic baseline reconstructs the exact same class-pair tables using the 18 observed anchor outcomes and obtains 108/108. An oracle per-seed, per-relation majority (using evaluation labels) gives 73/108. No superiority to symbolic learning or general AI. The strengthened admission gate (all final and intermediate responses correct, strict-zero controls, no early or unused output) fails. New components are not deployed in the large network. No fresh historical 25 behavior replays with these active paths; previous large-network integration plan remains incomplete. Natural-language performance was not tested in this stage.

## Reproduction

From the source root on Linux x86-64, NumPy, g++, OpenMP:

```sh
make build
python -O -m apexbio.abstract_reasoning --seed 887011 --phase test --candidate 1 --out /tmp/abstract_test_887011.json
python -O -m apexbio.abstract_reasoning --seed 887011 --phase test --candidate 1 --ablate --out /tmp/abstract_ablate_887011.json
python -O -m apexbio.abstract_report
make -j 2 guarded novelty transaction isolation predictive auto-revision
python -O -m unittest discover -s tests -v
python -O -m apexbio.cli roundtrip --cp /path/to/TRANSACTION_PARENT_2600 --pin eef3436645ddb5a0b3113b573b0bf3d7d9ee54e6f80b925a4866c4f32b5b2787 --out /tmp/abstract_roundtrip.json
```

Repeat the two experiment commands for seeds 887012 and 887013. The full report verifier reconstructs plans and evaluator labels and recomputes metrics from recorded spikes, without rerunning the solver. Unit suite: 177/177, including 13 added tests; this includes report integrity checks, not 177 new physical behavioral experiments. Zero reported invalid compartment steps in the final trials. Two incomplete parallel launches do not contribute to any count.

## Next gate

1. Fix short-delay joint silence without feeding the target to the circuit. Test a common staged readout, phase-independent integration and adaptive gain on fresh dev/test splits. Compare competition with the exact same excitation weights and save graph digests across arms. Require strict-zero controls and 100% joint uniqueness before promoting on this assay.
2. Replace exact context equality with learned representations supporting noisy, partial and overlapping contexts. Train from raw Russian sentences using content-disjoint corpora; test entirely unseen lexemes, constructions and relations. Compare counts, symbolic baselines and a simple learned distributional model. Do not claim semantic discovery from the current anonymous grammar.
3. Separate induction, physical binding, relation discovery and causal validation. Test withholding entire class-pair outcomes, relation composition across steps and uncertainty calibration; do not merely increase the number of observed table entries.
4. Only after behavior gates pass, deploy to an isolated candidate of the 62,700-neuron graph. Preserve all prior contact weights and run old 25 behavioral regressions with active new paths. Complete large-network isolation and transaction tests; preserve state 2600 as rollback.
