# SYNERGY V63 — first complete document, EOS recovery and continuous four-query sequence

Full V62 native solver, unchanged C++ source and binary; 58,700 cells, 469,600 compartments. Continued from the hash-verified V62 pair 256 checkpoint to 415/19,687 ordered lexical transitions, completing the first of 50 documents. Native base/bridge/bank plasticity remained enabled; the 127,104 specialized cognitive contacts were frozen during lexical teaching. Intermediate consolidation follows V62. No full epoch or original long-text generation claim.

The historical eight two-sentence probes remained correct (8/8), but one extra spike in the first word ensemble occurred 1.5 ms after EOS. Added two uniform repetitions of the existing EOS-to-first-clause inhibitory contacts (3,456 contacts); no existing contact/weight changed. The candidate graph yielded 8/8 exact two-clause traces and 8/8 strict silence on the same tuning set. Native checkpoint roundtrip 4/4. Historical pre-tuning controls: lexical 4/4, predicted transitions 2/2, exploration exhausted. These are finite engineered probes, not independent language benchmarks.

One continuous trajectory: four probes, no reset or mode changes between queries, external fixed 60-ms gaps, original 9.5-ms episode and 12-ms position pulses. Exact 4/4, strict silence 4/4, zero idle speech or selector spikes. Both pulses shortened to 3 ms: exact 1/4; memory-only 3 ms with 12-ms position: 3/3 completed exact, strict 2/3, fourth interrupted. These short-pulse results do not establish autonomous context retention.

## Reproduction

First extract the original SYNERGY_V62_EXPANDED_CONTINUOUS.zip (SHA-256 f60fc091343eccf13bbfe340b87a37a6bb738c5f117549811f379db3d46b18bd). Verify its SHA256SUMS. Extract this incremental V63 package over that directory and verify SHA256SUMS_V63. Trusted Linux x86-64 native snapshots, Python 3, NumPy and compatible OpenMP/libstdc++ required.

```sh
cd synergy_v62
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
python run62.py roundtrip --cp quench63a/checkpoint --out reproduced63_roundtrip
python run62.py regress --cp quench63a/checkpoint --out reproduced63_regress --controls
python continuous63.py --cp quench63a/checkpoint --out reproduced63_chain
python continuous63.py --cp quench63a/checkpoint --out reproduced63_short --episode-pulse 30 --current-pulse 30
python train62.py --cp quench63a/checkpoint --out next_training --stop 447 --interval 8
```

This incremental archive contains the V63 checkpoint, tuning/chain drivers, training logs and raw traces, but requires the original V62 archive. To reconstruct untuned pair 415, copy base.bin, chem.bin, bank.bin and steps.json from quench63a/checkpoint to training63e/pair_000415 (their hashes match the untuned manifest). Then reproduce tuning with `python quench63.py --cp training63e/pair_000415 --out reproduced63_quench --extra 2`. Use fresh output directories. Previous V60 independent lexical run to pair 160 is not merged into this state. The full corpus, free speech, 160k situations, matched Transformer evaluation and general intelligence are unfinished. The 4-query chain uses external cues and engineered grammar, not autonomous conversation.
