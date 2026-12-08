# V63 — first complete document and continuous four-query sequence

Full V62 electrochemical solver unchanged. 58,700 cells / 469,600 compartments; corpus cursor 256→415 / 19,687, 1/50 complete documents. Native base, bridge and bank plasticity active; specialized cognitive contacts frozen during lexical teaching (127,104/127,104 preserved). No full epoch.

Eight historical two-clause planning probes: 8/8 after training, strict post-EOS silence 7/8. Added 3,456 uniform EOS-triggered inhibitory contacts (two additional repetitions, six total); existing contacts and weights preserved. Reused tuning probes: 8/8 exact and 8/8 strict silence. Native roundtrip 4/4. Before tuning: lexical 4/4, prediction 2/2.

Four sequential cue episodes with no state reset or mode change between queries: 4/4 exact, 4/4 strict silence, no idle speech/selector spikes; 60 ms externally scheduled gaps. Both pulses 3 ms: 1/4 exact; episode pulse 3 ms with position 12 ms: 3/3 completed exact, 2/3 strict, fourth interrupted. This is not autonomous context retention or free Russian speech.

Incremental archive SYNERGY_V63_CONTINUATION.zip SHA-256 366f0a809bd327c279c4d787263c3944ca6defe4ce8e41a82db5f440054295ec contains native pair-415 checkpoint, raw traces, drivers and 32 verified payload files; requires original V62 archive. It is not uploaded to GitHub in this commit. Extract V62, verify SHA256SUMS, overlay V63 and verify SHA256SUMS_V63. See archived README63.md.

Reproduce on compatible Linux:
```sh
cd synergy_v62
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
python run62.py roundtrip --cp quench63a/checkpoint --out reproduced63_roundtrip
python continuous63.py --cp quench63a/checkpoint --out reproduced63_chain
python train62.py --cp quench63a/checkpoint --out next_training --stop 447 --interval 8
```
The hypothesis that rich electrochemical dynamics enable better cognition than abstract activation units is not yet established by a matched Transformer benchmark. No completed corpus epoch, independent generalization or AGI claim.
