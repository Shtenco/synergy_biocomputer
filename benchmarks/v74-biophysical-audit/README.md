# V74 audit — biophysical contribution, regression and continued corpus training

Fixed V73 repository inventory: 33/33 complete branch-tip trees, 8185 file entries with inherited duplicates, selected high-value source/results read. Not every unique remote blob read, not every historical experiment rerun. Local earlier audit checked Python syntax (75 paths) and JSON parsing (529 paths), 15 available ZIPs and 664 manifest entries. Exact native checkpoint V73 restored. Full Git clone unavailable; GitHub connector call limit blocked aggregate blob recount. Main is not a self-contained native snapshot distribution.

Original solver unchanged, 60,700 cells, 485,600 compartments. Continued original corpus 2071 -> 2103 -> 2135/19687, 5/50 documents. All 217408 cognitive contacts exact; no invalid integration steps or missing teaching spikes. Native checkpoint restored byte-for-byte 4/4. Short historical test at 2135: 8/8 exact and silent, 2/2 predictions, lexical exact-set 2/4. Four known V71 chains exact.

Long-horizon regression at 2103: both first plans and second actions/predictions correct, only 1/2 full second cycles and 0/2 complete terminal silence through 200 ms. Late observed spikes: 752 and 855. Disabling 154 later specialized links on first route yields an identical observed trace; these links are not necessary for that failure. Does not identify the causal base-weight or migration mechanism.

Paired chemistry ablation at 2135: optional extrasynaptic glutamate/GABA cycle only. Other ion, membrane and chemical mechanisms stay enabled. Four known chains exact in both conditions, 14/14 tokens in each, all four pairs of sampled traces differ. Max relative error of reduced transmitter-equivalent mass conservation 3.55e-13 (first recorded time to end). No demonstrated task accuracy benefit of this optional chemical cycle on this limited test. No claim about actual human cells or superior intelligence.

Historical strengths: V49 495/495 native vs 103/495 small Transformer equal presentations, table control 495/495; V48 near tie against replay Transformer under equal local time. V50 structured grammar 216/216 vs 46/216 but factorized lookup 216/216; V51 long texts recombine memorized paragraphs. V38 held-out multi-hop 24/24 in synthetic worlds; V73 distributed output 12/12 learned but 0/12 novel contexts. Original corpus generated from only 48 distinct paragraphs, four prompt families; 1416-token vocabulary. Diagnostic teacher resets and frozen cognitive paths remain. Native contrastive plasticity, independent grammar, sustained general planning, full corpus, 500k integrated system, free prose and superintelligence are unestablished.

Archives supplied separately. Overlay V62, V63, V65 primary, V66 primary, V67, V68, V70 primary, V71 primary, V72 primary, V73 primary and V74 primary; use V74 route-state archive for exact intermediate 2103. Verify every manifest before subsequent overlay. Full 33-branch manifest, raw traces, and local checks are in supplied V74 report/archive. Do not mutate immutable checkpoint paths.

Reproduce in synergy_v62:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
python audit74_routes.py --cp train74a/pair_002103 --out verify_route0 --start 0 --stop 1
python audit74_routes.py --cp train74a/pair_002103 --out verify_route0old --start 0 --stop 1 --historical-only
python score67.py verify_route0/result.json --out verify_route0_score.json
python audit74_chem.py --cp train74b/pair_002135 --out verify_chem_on --start 0 --stop 2
python audit74_chem.py --cp train74b/pair_002135 --out verify_chem_off --start 0 --stop 2 --cycle-off
```
