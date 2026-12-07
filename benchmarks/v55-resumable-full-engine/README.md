# V55 — resumable original electrochemical engine
Status: 64/19,687 committed transitions, 0/50 complete documents, no paired final result. The complete runnable source/state release is separately distributed as SYNERGY_V55_RESUMABLE_FULL.zip, 163,310,889 bytes, 65 files, SHA-256 e730f4881652fc8b666a625bc8ae86c3ee0a158b365e6fb09158ffb3228e64e9. It includes the original and corrected C++ sources/binaries, train55.py, verify55.py, run_full.sh, original corpus, two committed 250 MiB native states (56 and 64), logs, checkpoint manifests, direct-vs-resumed hashes, Transformer outputs and controls. GitHub contains this compact transcription, protocol and exact one-character fix specification; the large runnable ZIP and driver are not fully uploaded here.

From a clean extracted release, verify SHA256SUMS once, then run:

```sh
sha256sum -c SHA256SUMS
bash run_full.sh
```

The foreground script has no --max-pairs limit, resumes only committed state, preserves orphan generations and runs the 8 physical lexical probes after full consolidation. Restart with the same command after interruption; use a trusted compatible Linux x86-64 environment, Python/NumPy/PyTorch CPU, Bash and flock. The immutable input checks and per-checkpoint hashes are checked on resume. The original binary and corpus must not be modified in place. This is a full-physics lexical subsystem, not all historical modules integrated. No guarantee of grammatical or semantic adequacy after completion. See summary.json.
