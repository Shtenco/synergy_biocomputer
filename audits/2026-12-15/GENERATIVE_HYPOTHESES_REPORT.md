# APEX BIO — Generative hypothesis synthesis and structural repair

Research continuation of the unified APEX BIO system. **Experimental, not promoted.**

## 1. Objective and scope

The previous reflective engine could select among three supplied graph models but could not produce a new model. This stage adds two bounded digital hypothesis mechanisms, compilation of generated rules into the existing physical model, and causal/paired checks on unseen observations. Neither module constitutes autonomous neural hypothesis generation, general intelligence, or a proof of superintelligence.

All previous sources, evidence, master prompt and checkpoint formats are retained. The principal physical checkpoint remains cursor 2600 (62,700 modeled cells, 501,600 compartments, 629,184 graph contacts, 247,232 cognitive contacts). No new corpus training, GitHub or Drive writes. Prior integrated rules candidate (631,488 contacts) unchanged. Large-network integration remains blocked; no active-controller historical behavior regressions or independent natural-language assessment were run in this iteration.

## 2. Bounded synthesis from partial observations

`apexbio.generative_hypotheses` constructs all invertible affine programs over three bits, with a bias and three linearly independent binary columns. This gives 8 * 7 * 6 * 4 = 1,344 distinct permutations. The separate verifier enumerates all 8! permutations and filters by the affine identity `f(a XOR b) = f(a) XOR f(b) XOR f(0)`. The two enumerations match exactly. The synthetic environment is produced independently by compositions of reversible bit gates; the learner receives only an observation callback and fixed tie-breaking order. It does not receive the hidden table or held-out outcomes.

Minimax query selection progressively reduces the version space: 1344 -> 168 -> 24 -> 4 -> 1. One further distinct observation must corroborate the unique model. The remaining three inputs are never queried during synthesis. A staged model is not a guarantee of real-world truth. For the physical assay the complete inferred program is compiled to synthetic teacher pairs. These include predictions for unqueried inputs, not actual withheld labels. Hence this is **digital rule induction followed by physical compilation**, not unsupervised neural rule induction.

Calibration seed 894001; frozen test seeds 894011, 894012, 894013, 894014. Each has 1,300 modeled neurons and 10,400 compartments, two working-memory domains, physical history and two separately learned operators. The persistent41 engine and gains are unchanged. Each held-out source is tested after a 20, 60 or 100 ms model-time delay, starting both arms from the same physical state. One arm has only the five externally observed edges, the other eight program-generated edges. One additional causal cut per seed. All measurement traces and frozen identities are included.

| Metric | Test result |
| --- | ---: |
| External observations | 20 (5 per environment) |
| Held-out one-step predictions, inferred model | 12/12 |
| Held-out full trajectories, inferred model | 12/12 |
| Held-out one-step predictions, observed-only | 0/12 |
| Held-out full trajectories, observed-only | 0/12 |
| Observed-only final sets | 1/12 (self-loop gives empty final history; full trace is wrong) |
| Observed-only silence controls | 12/12 |
| Cut controls | 4/4 |
| Physical episodes, all arms | 28/28 expected traces |
| Thresholded physical steps | 71/71 |
| Preserved context and witness on measured steps | 71/71 each |
| Origin payload roundtrips | 112/112 |
| Invalid compartment steps | 0 |

The symbolic learner predicts the same 12/12 held-out transitions; physical superiority is not demonstrated. Accuracy on the observed-only comparator shows the contribution of the digital synthesis plus synthetic teaching, not a performance advantage over an equally informed symbolic learner.

## 3. Explicit identifiability counterexamples

Digital stress, 128 seeded gate-composition environments (not physical trials): 384/384 held-out transitions within the assumed grammar. Three observations leave four candidates in all 128 cases; four leave one unconfirmed candidate; both fail closed. Changing the confirmation value by swapping it with a hidden target produces a non-affine permutation and all 128 such contradictions reject staging. Conversely, swapping two unobserved targets preserves all five observations. Every one of these 128 out-of-grammar counterexamples is incorrectly staged as the original affine program, with only 128/384 correct hidden transitions. This is an information limitation, not something that a more elaborate decoder can solve from the same observations.

## 4. Structural extension after a contradiction

`apexbio.generative_repair` extends a staged affine program with a single output transposition. It scans new observations in a predeclared order until a mismatch. Given a reversible old table, the mismatched target identifies the other source that must be swapped to preserve bijectivity. It synthesizes this modification, then requests a separate observation of that other source. Only if it matches does the model stage. Prior inconsistent observations or missing confirmation reject or leave the result incomplete. This is a deliberately narrow repair grammar, not arbitrary program invention.

The old model is synthesized using the earlier five-observation protocol. The environment then changes by a randomly generated transposition; all new test permutations are outside the affine family. The new model is trained in a separate pair of link banks. The old links are not edited; prior graph address rows and weights are compared exactly by link ID. The experiment checks consequences on input sources not queried during the repair, including paths that traverse the changed edges. The changed edges themselves have been corroborated during repair; the generalization target here is **unqueried multi-step consequences**, not a prediction of a still-hidden changed edge.

Calibration seed 894021. Frozen test seeds 894031, 894032, 894033, 894034. Six new observations allowed per environment; actual 4, 3, 2, 4. Remaining test queries 4, 5, 6, 4. Two arms run from identical physical snapshots with the same memory and timing. No alternative weights are overwritten.

| Metric | Test result |
| --- | ---: |
| Successfully staged structural extensions | 4/4 |
| New observations | 13 |
| Unqueried source queries | 19 |
| Old model full trajectories in changed environment | 9/19 |
| Repaired model full trajectories | 19/19 |
| Old/new model final set correctness | 9/19, 19/19 |
| Paired physical episodes | 38/38 expected model-specific traces |
| Physical steps | 176/176 |
| Context and independent witness windows | 176/176 each |
| Origin payload roundtrips | 152/152 |
| Old graph contacts preserved across four networks | 98,304/98,304 |
| New contacts across four networks | 16,384 |
| Invalid compartment steps | 0 |

Digital stress on 32 seeded base programs, each tested with all 28 possible transpositions: 896/896 exact with eight-query budget, 800/896 exact with six-query budget, 96/896 abstentions. A total of 1,792 single erroneous observations (each of the two endpoints separately) yields zero false stages with full budget. All 32 unchanged environments are identified as unchanged with eight observations. Coherent corruptions of two observations are indistinguishable from genuine swaps; all 896 paired-corruption traces can stage the incorrect model if the environment actually remained unchanged. No claim of perfect robustness.

## 5. Reproducibility and engineering

- Initial source archive: all 1,100 payload hashes verified. Only README and Makefile intentionally changed among previously listed files; master prompt unchanged.
- Twelve compatible existing shared libraries reused locally after verifying matching C++ inputs, including the persistent41 wrapper and base. No new native source changes. The source archive does not distribute compiled libraries.
- Makefile test target now includes the previously missing persistent prerequisite.
- All 316 tests pass under `python -O`, including 20 synthesis and 14 repair tests. Reports independently recompute expected trajectories, candidate counts, demonstration coverage, frozen source identities, memory, masks, timing, and origin hashes. They reject tampered observations, spikes, masks, history, origin files, and weight-preservation flags.
- Both large physical archives pass CRC and all five payload hashes each (10/10); not a fresh large native roundtrip.
- During repair calibration, a naive old-contact prefix comparison failed because the native exporter groups records by destination neuron; corrected comparison filters by old link IDs, then checks address arrays and weights bitwise. Initial failure preserved in `evidence/generative_repair/dev_initial_export_order_failure.log`. A combined test execution reached the tool execution limit in the third seed; partial log preserved, third and fourth seed run separately without parameter changes. All final reports are complete.
- Eight test networks in the two different experimental series; 66 physical episodes, 247 measured hops and 264 origin payload comparisons. Calibration and digital stress excluded from these totals.

From the source directory:

```sh
export OPENBLAS_NUM_THREADS=1
make build guarded novelty transaction isolation predictive auto-revision recursive continuous history self-history persistent
python -O -m unittest discover -s tests -v
python -O -m apexbio.generative_report --out /tmp/generative_verified.json
python -O -m apexbio.generative_repair_report --out /tmp/repair_verified.json
python -O -m apexbio.generative_hypotheses --seed 894011 --out /tmp/generative_894011.json
python -O -m apexbio.generative_repair --seed 894031 --out /tmp/repair_894031.json
```

The stored evidence is pinned to the locally reused persistent engine hash. A fresh build can be audited against the source but may have different binary provenance; use a fresh freeze and separate report rather than relabeling historic traces.

## 6. Next gating milestones

1. Distinguish the current model's predictions, externally confirmed facts, and uncertainty at each physical inference step. Select informative new observations to discriminate competing rule families, not merely within one family.
2. Extend and compare grammar discovery to non-bijective, partially observable, and noisy transitions, with protected held-out tests and matched symbolic baselines. Add multi-step planning under uncertainty.
3. Replace the purely digital model selector with learned local confidence/competition; retain failure-safe rollback and old knowledge. Ensure full physical provenance through persistence.
4. Integrate only a verified compatible version into the large candidate; run 25 historical behavioral regressions with active new paths, the remaining isolation checks, and external Russian language evaluation.

This stage does not solve open-ended rule invention, free Russian speech, general intelligence, or superintelligence. No checkpoint promotion.
