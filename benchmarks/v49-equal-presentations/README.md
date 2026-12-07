# V49 — exact equal-presentation learning benchmark

Primary sample-efficiency protocol: identical ordered observations and all repeats, fresh task weights, same test prompts. The historical equal-time protocols remain separate compute-budget diagnostics.

See [summary.json](summary.json). Detailed evidence, frozen drivers, native sources/binary, tuning trials, logs and the independent verifier are in the separately distributed archive `SYNERGY_V49_EQUAL_PRESENTATIONS.zip`, 324,603 bytes, SHA-256 `335812ea795694271c4aed30a93b85ca6fb1ed09f4825b73477c524be9e1a7a4`. The GitHub directory contains the compact summary and protocol, not the full archive.

From a clean extracted copy (preserve original evidence before rerunning):

```sh
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python equal49.py tune --out equal49/tuning.json
for p in stream shared_replay; do
  for s in 49111 49121 49131; do
    python equal49.py native --seed "$s" --policy "$p" --out "equal49/native_${p}_${s}.json"
    python equal49.py transformer --seed "$s" --policy "$p" --tuning equal49/tuning.json --out "equal49/transformer_${p}_${s}.json"
  done
done
python verify49.py
```

CPU-only, two threads, 1,000-cell V48 physical overwrite engine with early EOS. Trusted compatible x86-64 binary provided; optional rebuild: `g++ -std=c++17 -O3 -fopenmp -shared -fPIC engine/deep_v48.cpp -o engine/deep_v48.so`. Transformer 72,576 parameters, 2 layers, 4 heads, width 64, FFN 128. Development seeds 49101 and 49102, test seeds 49111/49121/49131. Both models get exactly 41 records per world in stream or 165 in shared replay. Native uses two stimulation windows per pair; batch-1 Transformer uses one update. Ordered training streams and hashes verified from recorded observations. Output symbols are state IDs and EOS, not language tokens. Exact lookup also succeeds. No arbitrary unseen rule family, natural language, fully continuous membrane state or official AGI evaluation. Timing varies by VM. One unfinished native run was rerun unchanged. Scope and caveats are part of the benchmark, not optional.
