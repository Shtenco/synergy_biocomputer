# APEX BIO — REFLECTIVE HYPOTHESIS ENGINE

## Status and scope

This is a research extension to PERSISTENT REASONING, not a promoted main-network model. Its objective is to separate prospective physical inference from evidence-based selection among competing, already learned models. It neither invents arbitrary new hypotheses nor rewrites learned synapses on conflicting evidence. The main cursor remains 2600. Existing code and evidence are retained; only the README is extended. The native persistent41 worker is reused without changes.

## Mechanism

Three candidate worlds share five directed edges and differ in the continuation from node 3. H0 continues through nodes 4, 5, 6; H1 inserts node 7 before that continuation; H2 reaches node 6 directly. The candidate graphs are explicitly supplied during training, not discovered autonomously. Logical node identities and ensemble placements are permuted by seed. Each worker has 65 groups of 20 modeled neurons (1300 cells, 10400 compartments). Each model has its own forward and reverse alternating transition-link pair; the recurrent context, witness and history share the same physical substrate.

For each of four source queries, the worker stimulates the source and a separate witness, allows a delay, and saves four native checkpoint files. Each alternative forecast restores that same snapshot, verifies model time, domains, link mask, weight digest and four-file byte roundtrip, then invokes persistent41 with the respective trained transition pair. Hypothesis branches run sequentially; they are not simultaneous conscious thoughts. There is no global reset within a forecast. The native controller schedules physical transitions and uses the recurrent history to remove already reached nodes. The raw spike traces and final measured history are recorded. A separate oracle performs graph traversal for evaluation only; it is not used to obtain the physical forecast.

The digital Evidence controller uses forecasted sets of reachable nodes to select models. An uninformative observation preserves ambiguity. The next query maximizes worst-case elimination of candidates (ties use query order); this uses only model predictions. After a model has been selected, incompatible evidence stages a revision without overwriting its old preference. Two distinct query IDs supporting the same alternative are required to commit. A duplicate query is not independent confirmation. A supporting observation of the original model rolls back the tentative revision. Incompatible alternatives, contradictory repetitions and an observation matching no candidate clear the tentative revision. The latter is explicitly reported as out-of-library, not learned as a new model. All model weights are kept intact. The policy is engineered and digital; no Bayesian calibration, learned attention, or physical encoding of the preference state is claimed. Distinct query IDs are a protocol safeguard, not statistical independence of evidence.

## Actual experiments

One development seed 893001 and three held-out physical layouts 893011, 893012, 893013. Same graph family and frozen configuration. Four query sources per seed, with delays of 20, 100, 60 and 100 ms of modeled time. Three alternatives per query, plus one cut control at query zero, branch order randomized. Each run is separate. The report checker compares every recorded thresholded frontier, transition, history before/after, and memory window against the graph oracle. A valid empty reachability answer is distinguished from a non-complete native inference. The complete run records are under `evidence/reflective_hypotheses/`.

| Metric (three test layouts, excluding development) | Observed |
|---|---:|
| Candidate physical forecasts | 36/36 |
| Cut controls | 3/3 |
| Native branches | 39 |
| Exact physical transition windows | 141/141 |
| Context retained at sampled windows | 141/141 |
| Independent witness retained at sampled windows | 141/141 |
| Restored origin payload hash comparisons | 156/156 |
| Unchanged graph weight digests after each branch | 39/39 |
| Invalid compartment steps (reported summaries) | 0 |

The development run separately completed 13 branches. The physical trace verifier evaluates stored logs, not independent physical reruns. The temporary branch-origin payloads are not retained in the source archive; exact roundtrip checks ran within each physical worker. Reproduction regenerates them. The three new seeds randomize placements but do not constitute held-out topology or natural-language tests.

## Digital evidence replay

The simulator supplies ground-truth graph reachability observations, after the physical candidate predictions have been recorded. This tests an evidence policy with physical predictions as input, not 99 further physical inference runs. Each test starts from a fresh digital policy state. All ordered model changes are covered on all three test layouts.

| Episode type | Passed |
|---|---:|
| Select informative query and identify model after ambiguous evidence | 9/9 |
| Confirmed model change, duplicate evidence does not commit | 18/18 |
| Isolated incompatible observation, then rollback | 18/18 |
| Conflicting alternatives, then rollback | 18/18 |
| Contradictory repeated query, then rollback | 18/18 |
| Observation outside all candidates, with no pending revision | 9/9 |
| Observation outside all candidates, with pending revision | 9/9 |
| Total | 99/99 |

These outcomes do not establish that the rule is generally optimal. A symbolic graph traversal and the same digital policy can exactly reproduce these tasks. In particular, the current system chooses among a finite supplied library and cannot synthesize a new graph if none matches. No superiority over a symbolic comparator is demonstrated. The rules are deliberately simple and use clean deterministic synthetic observations; correlated mistakes, unmodeled latent variables, stochastic worlds, adversarial data and real experimental costs remain untested.

## Engineering and state integrity

All 1087 parent-manifest files matched before modification. Eighteen new automated tests cover evidence handling, query selection, branch coverage, and rejection of altered traces, memory, clock and weights. All 282 automated tests passed in this turn in Python optimized mode. The two large checkpoints' five manifest payloads each match the recorded hashes; no large physical state was loaded for a new behavioral replay, and no main-state training occurred. Their archives and old source archive were not modified. No Google Drive/GitHub writes. The source archive excludes compiled libraries, transient caches and temporary snapshots; it includes preserved historic source/protocol material and the new raw logs. See state_integrity.json and parent_integrity.json for actual digests.

## Reproduction

From the extracted source root, Linux x86-64, Python 3.11+, NumPy, g++ with OpenMP:

```sh
python -m pip install -r requirements.txt
make persistent
mkdir -p /tmp/apex-reflect-new
OMP_NUM_THREADS=1 python -O -m apexbio.reflective_hypotheses --seed 893001 --out /tmp/apex-reflect-new/dev.json
for s in 893011 893012 893013; do
  OMP_NUM_THREADS=1 python -O -m apexbio.reflective_hypotheses --seed "$s" --out "/tmp/apex-reflect-new/$s.json"
done
python -O -m apexbio.reflective_report --folder /tmp/apex-reflect-new --out /tmp/apex-reflect-verified.json
make build guarded novelty transaction isolation predictive auto-revision recursive continuous history self-history persistent
OMP_NUM_THREADS=1 python -O -m unittest discover -s tests -v
```

For the existing evidence use `python -O -m apexbio.reflective_report --out /tmp/apex-reflect-recheck.json`. Use fresh output paths. The worker checks identical origin bytes inside its own process; this protocol does not claim isolation against untrusted native snapshots or hard power loss.

## Next acceptance gates

1. Make hypothesis identity, support, conflict, confidence and revision history explicit, persist them across process restart, and support incomplete or uncertain physical observations without incorrectly concluding that a model is false.
2. Construct candidate hypotheses from incomplete observations (rather than manually supplying all alternatives); test novel graph topologies and entirely missing models. Compare sample efficiency and resource cost against symbolic and conventional learned baselines.
3. Move evidence selection and confidence into causal learned physical circuits; compare paired ablations of their influence. Integrate safe rollback and local weight learning with the predictive mechanism. Preserve existing knowledge.
4. Test active queries against stochastic, correlated and misleading observations; require calibration and explicit abstention.
5. Integrate with the principal 62,700-cell architecture only after large-state memory preservation and active-path behavioral regressions. Complete outstanding integration tests and evaluate natural Russian language against strong baselines.

Promotion: FALSE. General intelligence and superintelligence are not established.
