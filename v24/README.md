# APEX BIO V24 — physical composition and routing
Research prototype, not AGI. Eight-compartment V21 dynamics preserved. Engineered ensembles, independent diagnostic episodes. No host selection of intermediate answers.

## Measured results (2026-12-06)
- 500,000 cells; 24M original + 18,432 V23 + 163,840 V24 candidate chemical contacts. 40,960 new nonzero conductances. 4/4 ten-hop queries (all intermediate states correct); first/middle/last cut 0/1 each. Legacy V23 3/3 re-tested; all parent weights exact. 8,337 distinct spiking cells; 153.5 ms simulated; 268.485 s wall; 1,542,489 arrivals; no invalid voltages. Most cells did not participate.
- Independent 12k topologies 73 and 74: 16/16 at 16/32 partial cues, each tested cut 0/8, both all-off controls 0/8.
- 6k context routing: seed84, 16/16 known context, 0/16 gate-disabled; both routes active 8/8 without context. Inhibitory route association trained; gate strength calibrated.
- 6k active clarification: seed91, ask 8/8 missing context, no ask 16/16 known context, resolution 16/16, ask disabled 0/4. Detector weights engineered and calibrated; environment answers context in a new reset diagnostic episode, not free-language dialogue.
- 4k operator induction: six four-way bijections, three observed pairs each; 6/6 withheld pairs, 18/18 seen, two-candidate ambiguity 6/6 after two examples. No prior/disabled 0/6 each.
- 12k/20k combined ten-hop few-shot probe with 4/8 categories: 2/2 paths whose ten constituent pairs are all withheld, 12/12 all queries. Remove uncommitted priors: 0/2 held-out, 10/10 other queries. Specified bijective hypothesis only, not general operator discovery.
- 12k native checkpoint: independent processes 2 vs 1 threads, identical output spike and final parent + extension hashes. V23 inactive in that particular checkpoint test. Combined V23/V24 live state requires three files. 500k extended-state restore not verified.
- Frozen V7 offline speech: 12/12 endings/EOS; disabled paths abstain 9/9. Fixed noun/time cue adapter, not autonomous language learning. Semantic appropriateness of first sentence not independently scored.
- 100k V20 corpus preserved in local release but not trained on at full scale.

## Reproduce
`python build24.py && g++ -std=c++17 -O3 -fopenmp -shared -fPIC deep.cpp -o deep.so`
`OPENBLAS_NUM_THREADS=1 python multi24.py --output pilot.json --controls none`
`OPENBLAS_NUM_THREADS=1 python fewshot_chain24.py --output fewshot4.json`
`OPENBLAS_NUM_THREADS=1 python fewshot_chain24.py --classes 8 --cells 20000 --seed 94 --map-seed 2482 --output fewshot8.json`
Full experiment also requires parent checkpoint and V23 chain weights from the reproducible ZIP. Full run was compiled before unused induction/snapshot functions were appended; final build not completely rerun on 500k. Archive: APEX_BIO_V24_reproducible.zip, 45,939,590 bytes, 54 entries, 53 SHA-256 entries verified; SHA-256 c51bf64665075590af3010106406742577dbad208966beda5e49bcac9fd8caa7. The archive itself, weights, and additional test drivers are not in this incremental commit. Main unchanged.
