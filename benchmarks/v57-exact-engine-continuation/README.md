# V57 — exact event indexing and resumable full-model lexical training

This is a finite verified continuation of the original V54 lexical experiment, not a complete long-language benchmark or simultaneous integration of every historical cognitive module. The two patch generators in this folder are byte-exact copies. Full separately distributed archive: SYNERGY_V57_FULL_ENGINE_CONTINUATION.zip, SHA-256 66de7c07db5a6ad687d0f93046200cca1003c683147b0c473108badfd7c26217. It contains the exact historical source, V55-V57 full source and binaries, resumable driver, 415-pair checkpoint, raw evidence, verification script and SHA256SUMS. The binary checkpoint is not on GitHub.

From an extracted trusted working copy:
```sh
sha256sum -c SHA256SUMS
python verify57.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python resume56.py train --engine engine/deep_v57_avx.so --folder checkpoints \
  --resume checkpoints/00000415-training --epochs 1 --interval 64
```

This resumes at pair 416 of 19,687 without retraining the prefix; consolidation occurs at the end of the complete epoch. Use the included exact executable on compatible hardware, verify hashes and topology; do not bypass identity checks. Every snapshot takes disk space, so preserve verified latest snapshots and manage obsolete ones. Checkpoint publication is atomic with respect to ordinary process interruption, not a power-failure durability guarantee. The original numerical solver is itself approximate. Physical lexical teaching retains V54's reset protocol; no free speech, continuous cognition or AGI claim. A full paired score requires all 50 documents and a matched independent evaluation. See summary.json.
