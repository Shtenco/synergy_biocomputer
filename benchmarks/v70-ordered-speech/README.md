# V70 — physical ordered lexical context, emission and finite recurrent speech

The unchanged V62 native electrochemical C++ solver was expanded from 58,700 to 60,700 cells (485,600 compartments), preserving all 379,520 old specialized graph contacts after coordinate remapping. Cross-zone adjacency may change at insertion boundaries. Original ordered corpus continued from V68 pair 1204 to 1571/19687; 4/50 documents. Teacher windows still reset and freeze specialized cognitive contacts. No full epoch, free prose, general intelligence or matched compute comparison is claimed.

Primary native checkpoint: `train70g/pair_001571`, 401,536 graph contacts, 157,056 cognitive contacts. All preserved exactly throughout final lexical training. Context bank: 8 learned three-word associations and engineered order-sensitive afferents. Isolated tests 32/32; all-lexical-link physical motor confirmation 24/24 at pair 1424 and again at 1571 (8 positives, 8 context-link cuts, 8 reversed inputs). Historical plans/strict ending 8/8, predictions 2/2, lexical exact-set 3/4. Full two-route long-horizon regression was not rerun; no claim of repair of V68 route regression.

Separate experimental native checkpoint: `refractory70b/checkpoint`, 447,616 graph contacts, 203,136 cognitive contacts. Added 16 learned context associations from two deterministic disjoint ten-word corpus spans, engineered context afferents and motor coincidence paths. `chain70.py` feeds back only its actual emitted word through the host with a reset per word; 8/8 words in each span, then no output. `feedback70.py` adds 16 engineered replay relays that feed both members of the new context pair without external word selection. Only two initial 3ms pulses, no subsequent input or reset. Before inhibition, repeated and out-of-order outputs. Delayed local E-I motor inhibition reduces repetition. A read-only burst scorer (`burst70.py`) developed after observing the first tuning trace counts all bins and clusters separated by >2ms, accepts clusters with >=4 spikes total. Under this exploratory metric the two learned spans produce all 8 words each in order, without extra accepted bursts over 120ms, while the original >=4-spikes-in-0.5ms-bin scorer gives 7/8 each. Second span was run with the same parameters and scorer. Matched control disables only replay paths, keeps motor inhibition, emits only first word for both spans in 60ms. This is finite engineered retrieval, not new prose, generic feedback, autonomous semantic planning or a blind held-out test. Both native checkpoints roundtrip exactly 4/4. Historical 8/8 and predictions 2/2 also retained on experimental state.

## Reproduction

Overlay prior V62, V63, V65 primary, V66 primary, V67 primary, V68 primary in order, checking each archive SHA256SUMS file before overlay. Overlay V70 primary and verify SHA256SUMS_V70_PRIMARY. Optional benchmark archive contains the native 1284-pair baseline; optional V70 speech archive contains separate native checkpoint and traces. Verify each manifest. All paths below relative to synergy_v62. Use same solver and Python dependencies (NumPy, PyTorch for comparison).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
python motor70.py --cp train70g/pair_001571 --out verify_motor --restore --start 0 --stop 4 --modes ordered,cut,reverse
python regress69.py --cp train70g/pair_001571 --out verify_historical --start 0 --stop 4
python train69.py --cp train70g/pair_001571 --out next_training --stop 1600 --interval 8
# after optional speech overlay
python feedback70.py --cp refractory70b/checkpoint --out verify_span1 --restore --start 0 --stop 1 --steps 1200
python feedback70.py --cp refractory70b/checkpoint --out verify_span2 --restore --start 1 --stop 2 --steps 1200
python feedback70.py --cp refractory70b/checkpoint --out verify_cut --restore --cut --start 0 --stop 2 --steps 600
python burst70.py --manifest refractory70b/checkpoint/manifest.json --out verify_bursts.json verify_span1/result.json verify_span2/result.json verify_cut/result.json
```

To reproduce graph-only experimental siblings chain70a, feedback70a, refractory70a, copy base.bin, chem.bin, bank.bin and steps.json from refractory70b/checkpoint into their checkpoint dirs and verify their manifests. The original feedback driver (cut removes all new feedback links including quench) is preserved as feedback70_original.py; feedback70.py implements matched replay-only cut. The previous immediate-inhibition variant was built before adding motor-only and delay CLI flags; the current refractory70.py defaults reproduce it.

The V69 60-row benchmark uses the same prefix at pair 1284 and a fixed sample. The host ngram decoder is NOT physical context. Transformer trained from scratch on the same prefix, 3 seeds, 1 and 20 epochs. Different model budgets/presentations, not matched compute; future rows use known vocabulary, exclude exact trained four-word contexts. `bench69/plan.json`, `scores.json`, `transformer69.json`, and `gen69/generated.json` retain raw comparisons. No meaningful long-text quality or generalization result. Next: universal learned feedback rather than per-context wiring, full contextual coverage, spontaneous EOS, longer open-ended generated language and matched resource budget; continue all 19,687 lexical transitions.
