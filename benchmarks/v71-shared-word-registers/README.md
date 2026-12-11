# V71 — shared word identity and role-separated contextual replay

Native V62 electrochemical solver unchanged: 60,700 cells, 485,600 compartments. Continued original corpus 1571→1664→1728/19687, 4/50 documents. All 157056 old cognitive contacts preserved; 60352 new specialized contacts in the accepted circuit, all 217408 unchanged in the final 64 lexical transitions. No missing teacher spikes or invalid numerical integration steps. Native teacher resets and frozen cognitive graph remain.

Seed 711664, 178 eligible shared-target families, 14 demonstrated contexts, 13 previous-role registers, 13 current-role registers and 10 shared output word ensembles. Native context-to-post association learned; fixed afferents, context-specific coincidence motors, shared output feedback and context competition constructed by a uniform algorithm. The speech probes enable only V71 speech links plus all lexical links, leaving old V70 contexts preserved but inactive. No host word selection, reset or mode change after initial 6 ms. Initial shared output 0/4, separate identity 0/4, separated roles 3/4, competition 4/4. Lower gains (.45 afferent, .10 lexical motor) improve current-only rejection from 3/4 to 4/4 with all four chains retained. Replay cut 4/4 stops after the first word. Role mismatch rejection 4/4. At 1728, frozen parameters: 4/4 learned chains (14/14 accepted bursts, two terminal periods). Two other paths stop due to missing next context; not semantic EOS. Fixed V70 burst scoring (gap >2ms, >=4 accumulated spikes); no deduplication. Independent start probes at 1728 with replay disabled: 14/14 learned pairs exact, 14/14 seeded unseen pairs silent (both identities allocated). Rejection is not prediction on unseen language.

Historical plans/strict silence 8/8, prediction 2/2, old positive motor probes 8/8, native restore 4/4. Lexical exact-set 2/4 (V70 3/4); all old targets retained, both new targets present in original teaching log. Long-horizon V67 routes and full old negative suite not repeated. Not free Russian prose, full corpus, matched Transformer comparison or AGI.

Reproduction: overlay V62, V63, V65 primary, V66 primary, V67, V68, V70 primary, then V71 primary. Verify each manifest before the subsequent overlay. Main state train71g/pair_001728. Optional pre-context 1664 and accepted 1664 archive checkpoints. Complete original traces, failed drivers and logs in main archive supplied separately. Native checkpoints are not stored on GitHub.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
python roles71.py --cp train71g/pair_001728 --out verify_final01 --restore --start 0 --stop 2 --steps 900
python roles71.py --cp train71g/pair_001728 --out verify_final23 --restore --start 2 --stop 4 --steps 900
python probe71.py --cp train71g/pair_001728 --out verify_pairs --start 0 --stop 7 --steps 300
python train69.py --cp train71g/pair_001728 --out next_training --stop 1760 --interval 32
# Rebuild from optional 1664 baseline:
python roles71.py --cp train71e/pair_001664 --out rebuild_roles --bus-quench --register-quench --afferent .45 --lex .10 --build-only
python competition71.py --cp rebuild_roles/checkpoint --out rebuild_competition --both
```
