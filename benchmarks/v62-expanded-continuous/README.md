# SYNERGY V62 - lossless coordinate expansion and finite continuous cognition

58,700 cells, 469,600 compartments. V61's 56,700 native cell records, 5,443,200 base/bridge/bank synapse records, 152,640 graph contacts and all 567 chemical zones were copied with explicit index mapping. 2,000 new cells were initialized by the original solver. 92 previously untrained lexical inputs were moved to new groups; the cognitive groups and learned lexical mappings were preserved. The former collision at ordered pair 220 was crossed. Future dynamics are not guaranteed identical after expansion: new cells and zone boundaries alter topology. The V62 C++ change permits validated explicit bank topology on trusted hash-checked snapshots rather than comparing migrated presynaptic IDs with a newly generated topology; no membrane, receptor or learning equation was changed.

The final checkpoint contains 256/19,687 sequential pairs (0/50 complete documents), 188,544 specialized graph contacts, 127,104 cognitive contacts preserved during lexical teaching. Base/bridge/bank plasticity was enabled. The original teacher protocol uses resets; this is not continuous corpus training. A fast EOS-driven inhibitory pathway plus 6 ms slow inhibitory decay eliminated the two observed late speech events. Eight related speech/planning regressions pass; strict silence uses the original 1 ms post-EOS grace interval. Two finite continuous two-query sequences (at 224 and 256) passed without a reset between them, with an externally fixed 60 ms silent gap. The original 20 ms decay control failed the second query. No claim of an autonomous scheduler, free language, complete human biochemistry, full curriculum, 500k integration or AGI. An interrupted run computed through pair 270 but only 256 is saved and counted.

## Restore and reproduce
Extract preserving the three sibling directories. From archive root run `sha256sum -c SHA256SUMS`. Requires Python 3, NumPy and compatible Linux x86-64 OpenMP/libstdc++ and native ABI. The included V61 parent is needed for the Python role metadata. No network.

```
cd synergy_v62
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
python verify62.py
python run62.py roundtrip --cp training288/pair_000256 --out reproduced_roundtrip
python run62.py regress --cp training288/pair_000256 --out reproduced_a --start 0 --stop 4
python run62.py regress --cp training288/pair_000256 --out reproduced_b --start 4 --stop 8 --controls
python continuous62.py --cp training288/pair_000256 --out reproduced_reverse --gap 600 --first 1 --second 0
python train62.py --cp training288/pair_000256 --out next_training --stop 272 --interval 8
```

`migrate62.py` can reconstruct the initial expanded checkpoint from included V61 binaries; the initial expanded binary set and intermediate training checkpoints are omitted to save space. Raw reports and their manifests are included. `verify62.py` checks saved evidence and hashes, not fresh solver runs. For source rebuild use `g++ -O3 -march=native -fopenmp -shared -fPIC engine/deep_v62.cpp -o engine/deep_v62.so` in a separate copy; the resulting binary may not have the archived SHA-256, and must not silently bypass the manifest identity check.

The separately distributed archive contains the full sources and native checkpoints. This Git commit records summary, documentation and the deterministic solver-source patch; it does not contain the archive or all drivers.
