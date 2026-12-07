# V50 — Russian after 50 equal presentations

See [summary.json](summary.json) for the compact verified numerical transcription. Full experimental code, C++ engines, raw outputs, development trials, independent recount and SHA256SUMS are in the separately distributed archive `SYNERGY_V50_RUSSIAN_50.zip`, 424,007 bytes, 35 files, SHA-256 `eab381a6f18e2a0612d1101d526fbf40b9324273810e29be7b5c85187b6d52d7`. GitHub contains the summary and protocol, not the entire binary archive.

From a clean extracted working copy (preserve the original evidence):
```sh
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python russian50.py tune --out results/tuning.json
python text50.py tune --out results/text_tuning.json
for s in 50111 50121 50131; do
  python russian50.py native --seed "$s" --out "results/native_${s}.json"
  python russian50.py transformer --seed "$s" --tuning results/tuning.json --out "results/transformer_${s}.json"
  python text50.py native --seed "$s" --out "results/text_native_${s}.json"
  python text50.py transformer --seed "$s" --tuning results/text_tuning.json --out "results/text_transformer_${s}.json"
done
python verify50.py
```

Linux x86-64, Python, NumPy, PyTorch CPU, C++17/OpenMP. Use trusted binaries; verify hashes. Native task associations start empty but architectural roles in the structured protocol are engineered; text-only uses generic short-context learning and host addressing. Same ordered 50 examples and no pretrained task weights, not equal computation. Test grammar is restricted to a small sentence family. No unrestricted speech, new vocabulary, general intelligence or official language benchmark. Ordinary lookup/n-gram baselines also achieve perfect scores. Time may vary. The verifier rechecks stored data, not reruns.
