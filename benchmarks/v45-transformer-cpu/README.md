# V45 vs Transformer: matched CPU benchmark

See the [main experimental atlas](../../README.md#29-matched-cpu-benchmark--synergy-v45-vs-обычный-transformer) and [summary.json](summary.json). Two archived V45 seeds, 36 repeated held-out local transfer prompts, shared host hypothesis search, original support observations. Warm-start native vs randomly initialized small causal Transformer. Equal local labels or equal measured local training wall time, not equal lifetime compute/FLOP. Lexical tokens (words and punctuation), not BPE. No official AGI evaluation.

## Source and reproduction

The three Python sources here are byte-exact copies of the benchmarked files. The full release, `SYNERGY_V45_TRANSFORMER_BENCHMARK.zip`, is 98,096,716 bytes with SHA-256 `c37f66a803065835164866777dab87c18f1d77a6be7e81e1212291e660668756`. It contains 110 files including the full original V45 source/dependencies, native binaries and checkpoints, fresh run logs, the detailed verifier and complete numerical evidence. That binary release has not been uploaded to GitHub. The exact original V45 ZIP dependency has SHA-256 `6dab7f3c8f77ef86308922847a9aa51f5ab6005cbfa7fb44c10443ca5cc52039`. GitHub alone is not a complete native runtime.

To rerun from the full release in a clean working copy, retain the archived V45/evidence directory, move the existing runs directory aside, create a fresh runs directory, then follow these commands from the V45 directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python ../instrument.py
for s in 45101 45102; do
  /usr/bin/time -v -o ../runs/native${s}.resource python timed_native.py --seed "$s" --output "../runs/native${s}"
done
for s in 45101 45102; do
  /usr/bin/time -v -o ../runs/transformer${s}.resource python transformer45_bench.py --native "../runs/native${s}/result.json" --output "../runs/transformer${s}.json"
done
for s in 45101 45102; do
  python lexical_native45.py "../runs/native${s}" "../runs/lexical${s}.json"
done
cd ..
python aggregate.py
python finalize46.py
```

Use trusted native state only, exact ABI, and the release's SHA256SUMS. The original aggregation script records the original VM hardware; update metadata when rerunning on other hardware. Timing, number of training steps and possibly scores may vary. The verifier checks stored results, not a rerun. The direct lookup control is included in finalize46.py in the full release.

Costs use a hypothetical identical $0.10/hour. Equal time excludes initialization and historical native pretraining. One-pass training is a particular optimizer schedule, not an optimized bound on Transformer sample efficiency. No result implies general language generation, AGI or hardware-independent cost advantage.
