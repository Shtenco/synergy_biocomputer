# APEX BIO V78 — goal chaining and context-selected recall
This is a delta archive. Extract the original SYNERGY_V77_JOINT_2400.zip first
(SHA-256 c1479a248ef1e97b91db3cd3f24307d6ce4d2b674d5469f80c04e44cbad57808), then extract this archive over that directory.
The underlying native engine remains unchanged. No AGI, superintelligence,
free speech, endogenous goal invention or genuine cross-domain transfer claim.

## Measured results
- Training 2400 -> 2464: 64 additional original corpus transitions; 6/50 completed documents; 587584 graph contacts; 223808 specialized contacts retained exactly; zero missing teacher spikes and invalid compartment steps.
- Learned outcome-to-goal-to-next-causal-circuit on original 2400 and repeated on 2464 with order context: 7/7 each (2 chained positives, 2 non-triggering positives, idle, 2 cuts). Only initial 3 ms cue. Goals are demonstrated, not invented; second circuit may start before first fully recovers. Trials use diagnostic resets BETWEEN trials, not inside a trial.
- Two explicitly selected actual corpus trigrams: rare "изменений , которую" once, common "казалось , что" four times. Context-only initial pilot: 4/5 (reversal false positive); order relay: 6/6. With all lexical links enabled, unique lexical output remains 0/2; correct words are among candidates.
- V71-style physical motor coincidence on joint checkpoint: 6/6 (2 correct selected outputs and 4 negative controls), while all lexical links enabled; context/motor mapping engineered. This is not a general grammar mechanism.
- Historical regression on training-only 2464 checkpoint: 8/8 two_exact and strict_silent; not repeated on final motor checkpoint. All four final native files restore/save bitwise.
- Final motor checkpoint: 591296 graph contacts, 227520 specialized; 62700 neurons; same cursor 2464. No lexical training after adding final goal/context/motor circuits.

## Reproduction (Linux x86-64)
Run from synergy_v62 in extracted directory, set OPENBLAS_NUM_THREADS=1, OMP_THREAD_LIMIT=3.
Use fresh output names to avoid overwriting evidence.
```
python train_integrated76.py --cp train77_joint/pair_002400 --out train78_replay --stop 2464 --interval 16
python goal78.py --cp train77_joint/pair_002400 --out goal78_replay
python context78.py --cp train78_joint/pair_002464 --out context78_replay
python context78_order.py --cp train78_joint/pair_002464 --out context78_order_replay
python goal78.py --cp context78_order_replay/checkpoint --out joint78_replay
python motor78.py --cp joint78_replay/checkpoint --out motor78_replay
python regress77.py --cp train78_joint/pair_002464 --out regress78_replay
python verify77.py --cp motor78_run/checkpoint --out verify78_replay
```
All learned and physical snapshots must be trusted and checked by hash. Original V77 files unchanged.
The full training intermediate binary checkpoints and isolated experiment checkpoints
are not duplicated here; their manifests and evidence are retained. No background
training is claimed. Historical V77 snapshots are required to reproduce this delta.
