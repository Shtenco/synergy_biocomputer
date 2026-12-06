# SYNERGY BIOCOMPUTER V42 - historical continuity and joint checkpoint

Research prototype, not a validated human brain or AGI. Parent V41 Git commit 02a083b39d6701345a819c3bd39c662a8d9dd24da24fc61fa94db9ba6d73269e. This release preserves the original V41 10,000-cell trained checkpoint and loads its F27 graph in a fresh engine instance. The V31 capacity bank is initialized on that graph, enabled alongside it, and trained on six actual original corpus records (36 ms). This does NOT continue the separate V40/V41 120-record bank, whose weights/topology differ. No claim of a newly acquired semantic skill.

Changes: `deep_v42.cpp` relaxes the graph-only checkpoint exclusion for bank31. The Python checkpoint wrapper MUST save/load base, graph, chemistry and bank files together and verify their hashes. Standalone graph saving is not a complete snapshot. All native checkpoint files require trusted matching ABI and topology. Original V38 source and exact diff are included. F27 and bank31 updates were not jointly optimized: the learned cognitive connections remain frozen during sensory training.

## Results
- V35 original planning protocol adapted only to select modern chemistry/size: 4/4 initial, 3/3 revised, 0/4 with individual paths cut (seed 3501, quick mode, 10,000 cells).
- Previous V41 checkpoint: exact replay of six arrays in `provenance/parent_checkpoint/replay.json`.
- V42: six records, 366,762 changed capacity weights, 2,092,213 update events, 16,896 old graph weights and contacts unchanged. Two-record replay from midpoint yields identical SHA256 of all four checkpoint components and seven identical audited arrays.
- The first long continuous retention test reached and saved both final/replayed checkpoints, but exceeded 65-second execution limit before it could write its final JSON. The separate isolated audit loads all four components, then probes four known combinations with resets: 4/4 initially, 4/4 after learning, 4/4 after replay. Continuous no-reset retention was not established by this test. Raw checkpoint manifests preserved, including the successful exact state replay.

## Reproduce
Python 3, NumPy, SciPy, eSpeak, g++/OpenMP, Linux x86-64. Verify SHA256SUMS. The compiled .so is supplied; rebuild from source for code review, do not load untrusted native snapshots. Corpus SHA256 is checked by the driver.

```
cd V42
export OPENBLAS_NUM_THREADS=1
BIO_ENGINE=$PWD/engine/deep_v38.so BIO_CELLS=10000 BIO_HETERO=2 BIO_THREADS=2 python legacy/inner35.py --seed 3501 --quick --output /tmp/legacy42.json
# Choose a new output directory and sufficient runtime; no timeout in this command.
python integrated42.py --parent provenance/parent_checkpoint --report evidence/parent4106.json --corpus corpus/world31_train.jsonl.gz --output /tmp/joint42 --episodes 4
python audit_joint42.py --parent provenance/parent_checkpoint --report evidence/parent4106.json --corpus corpus/world31_train.jsonl.gz --output evidence/joint
```

The `audit_joint42.py` invocation writes the audit result in the existing output directory. A checkpoint load is not transactional if an unexpected I/O failure occurs; hash verification and same-ABI trusted files are mandatory. The joint checkpoint mechanism does not cover arbitrary other extension banks. Historical V10/V11 programmatic alignment, V32 programmatic exploration, V33-V35 physical planning, and V26 role-ordinal training remain separate mechanisms; do not conflate the results.
