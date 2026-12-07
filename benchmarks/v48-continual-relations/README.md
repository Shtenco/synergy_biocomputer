# V48 — continual relational memory diagnostic

See [summary.json](summary.json). This directory contains a compact numerical transcription and the new local overwrite function, not a full native runtime. The full archived release is `SYNERGY_CONTINUAL_V48_BENCHMARK.zip` (SHA-256 `64012004820171336e1ea90d535f2b12ed0b707abbe33cd041aaba8974af176f`). It contains the complete C++ engine, Python drivers, raw outputs, hardware reports, independent verifier and integrity manifest. The binary archive is not on GitHub.

From a working copy of the extracted release directory:
```sh
sha256sum -c FREEZE.sha256
# Preserve original evidence in another copy before rerunning.
bash run_all.sh
python verify48.py
python continual48_eos.py native --seed 48111 --out results/eos48111.json
```
CPU-only, two threads, NumPy/PyTorch and C++17/OpenMP. See detailed local README for rebuild and platform notes. Native task weights start fresh but the simulator and architecture are pre-engineered. Equal measured local update time is not equal lifetime compute or end-to-end time. No external route search during model inference; full replay uses a training memory. Output symbols are state IDs and EOS. Three known-family worlds, no AGI or natural-language score. Full original local summary SHA-256 is recorded in summary.json. The EOS rerun is separate from the frozen paired benchmark.
