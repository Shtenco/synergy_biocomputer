# SYNERGY V61 — unified physical-state pilot

The original reconstructed V57 indexed solver is unchanged. The V60 lexical prefix (128 of 19,687 ordered pairs) is loaded, its 98 sufficient-statistic records consolidated locally, and V58-like episode memory, physical planning, V59-R sentence quenching and native visit34 exploration are installed on the same 56,700-cell state. The final checkpoint is at `synergy_v61/explore/checkpoint/`. This is a reconstruction of the missing V59 mechanism, not the historical V59 release.

## Reproduce the saved state

Extract the archive preserving both `synergy_v61` and `synergy_v60` directories. The included Linux x86-64 OpenMP binary is a trusted matching-ABI checkpoint dependency. Requires Python 3, NumPy and compatible libstdc++/libgomp; no network or external model weights. From the extracted root:

```sh
sha256sum -c SHA256SUMS
cd synergy_v61
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
python direct_restore61.py --out reproduced --probe
python replay61.py --out regression_a --start 0 --stop 4
python replay61.py --out regression_b --start 4 --stop 8 --controls
```

Only final native state binaries are included. Earlier stage manifests and raw evidence are included; scripts that reconstruct the experiment from its beginning require the original V60 recovery archive and its native 128-pair checkpoint. The direct loader reconstructs the exact native topology and loads the final four files without intermediate binaries or re-teaching. The raw recorded runs include failures and ablations. The summary distinguishes first-onset accuracy from strict post-EOS silence.

## Limitations

- One 5-state world, one base topology seed (53411), two distinct episode goals, eight repeated/related queries, and two novel environment transitions. No claim of broad generalization.
- No host chooses a plan/action/goal word during recall; the host encodes sensory cues, selects experimental mode, defines ensembles, fixed grammar and observation windows, and stops each episode. The exploration environment responds to a physically selected motor action; visit34 removes the visited novelty conductance and adapt34 learns from observation. Reset boundaries remain.
- 92 unused lexical input ensembles are temporarily reserved. Pair index 219 (zero-based; the 220th transition) would collide. Do not resume full lexical training with these allocations before a lossless expansion or remapping. Parent V60 state is not overwritten.
- Base, bridge and bank learning were frozen during structural integration. Native graph adaptation and consolidation are tested; full simultaneous plasticity is not. Strict post-EOS silence remains 6/8: two isolated residual spikes occurred 1.5 ms after EOS. No extra action was selected in those cases.
- Full 50-document and 160,000-situation training, new 500,000-cell test, matched Transformer/GRU and official ARC-AGI have not been completed. The solver is an approximate multi-compartment electrochemical model, not a complete calibrated human brain.
