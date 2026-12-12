# APEX BIO V77: integrated causal continuity

Actual native simulation, not an AGI or superintelligence result. The reduced electrochemical model is an engineering hypothesis, not a calibrated human brain. The original V76 native dynamics remain unchanged; deep_v77 adds read-only native state observation and a binary readiness detector. The external experimental driver polls this detector and delivers precommitted initial cues; it does not autonomously choose goals. The training protocol still uses teacher windows and diagnostic resets. Inference streams do not reset between queries.

## Results

- Joint checkpoint 2231 -> 2400, 169 additional lexical transitions, 6 completed documents of 50; 2400 / 19687. All 223808 specialized graph contacts preserved with exact weights, zero missing teacher spikes, zero invalid compartment steps. At 2368, canonical lexical contact records and weight bits match the primary V76 branch, 356864/356864. At 2400, 23552 lexical contact records have altered weight bits relative to 2368; total graph count 580672.
- Same 12-query causal-word stream at 2368: fixed 36 ms 7/12, fixed 54 ms 12/12, adaptive 12/12 (mean 53.6667 ms; range 46-61). Thus adaptive accuracy is not superior to the matched-latency fixed control. The readiness signal is based on physical variables, with engineered thresholds calibrated on a known pair at 2231. This is one known graph, not arbitrary transfer or independent replication. No intermediate cues, no inference resets, all graph weights unchanged. Two calibration queries are included in the 12-query sequence; remaining ten are other cues on the same graph.
- 2400: three additional continuous causal-word queries 3/3; original speech/planning regression 8/8 exact and 8/8 terminal silence (independent-reset diagnostics). Four native files roundtrip bitwise, including after extraction into a separate directory.
- Fixed 24-pair lexical test 2231 vs 2368: retention 6/6 -> 6/6; new source 0/6 -> 6/6; new edge 0/6 -> 5/6; unseen edge 0/6 -> 0/6. Hit is presence among output spikes, not unique correct answer. New-edge top1 0/6. Rare missed edge: comma -> Russian word "которую"; actual native x=162 and xy=1, conditional 0.00617284, below mode-2 pruning threshold 0.02. This is evidence for context-specific retention, not proof of emergent intelligence.

## Reproduction

Linux x86-64 with compatible CPU, Python 3, NumPy and OpenMP runtime. Native libraries included as tested; rebuilding can change hashes and requires explicit validation before updating manifest identity. Only use trusted hash-verified snapshots. `BASE_SHA256.json` and `EVIDENCE_SHA256.json` list hashes of all packaged files except those two manifests. The included V61 state and V60 drivers are required to reconstruct metadata. All original archive states remain immutable. A baseline checkpoint at 2231 for repeating training and before-learning comparison is in the separate original `SYNERGY_V76_INTEGRATED_2231.zip` (unzip over the directory; preserve this archive's files). The original primary 2368 comparison requires `SYNERGY_V76_PRIMARY_2368.zip`. These two V76 archives are not duplicated here. The 2240 and 2304 manifests are historical evidence only; those intermediate binary snapshots are not included.

Run commands from `synergy_v62/` with fresh output names:

```sh
export OPENBLAS_NUM_THREADS=1
export OMP_THREAD_LIMIT=3
python verify77.py --cp train77_joint/pair_002400 --out verify_new
python readiness77.py --cp train77_joint/pair_002368 --out adaptive_new
python readiness77.py --cp train77_joint/pair_002368 --out fixed36_new --mode fixed --fixed 360
python readiness77.py --cp train77_joint/pair_002368 --out fixed54_new --mode fixed --fixed 540
python score77.py --out scores_new.json adaptive_new/result.json fixed36_new/result.json fixed54_new/result.json
python readiness77.py --cp train77_joint/pair_002400 --out latest_new --queries 4,10,11
python regress77.py --cp train77_joint/pair_002400 --out regression_new
python learning_probe77.py --cp train77_joint/pair_002368 --plan plan77.json --out learning_new.json
python rare77_audit.py --cp train77_joint/pair_002368 --out rare_new.json
python train_integrated76.py --cp train77_joint/pair_002400 --out next_training --stop 2464 --interval 32
```

No autonomous goal selection, free speech, arbitrary cross-domain transfer, or emergence threshold demonstrated. Next research: learn context-conditioned rare associations; use the existing candidate-goal and exploration mechanisms to close native goal feedback without a host policy; evaluate independent held-out tasks and equal-budget statistical/Transformer baselines.
