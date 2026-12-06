# SYNERGY BIOCOMPUTER V40

Three separate experiments on the same exact integrated V38 native solver (10,000 neurons; 8 compartments per neuron). This release does not claim AGI, free speech, biological calibration or a unified trained cognitive graph. Prior V14 coherent microstories are recovered in `provenance/`.

## Experiments
- `story40.py`: shared lexical populations and fixed self-inhibitory circuit; pairwise observed event and lexical associations. Generic burst segmentation permits repeated words. Seed 4001 is development: 0/4 with no inhibition, 0/4 with 5-ms decay, 4/4 with 2-ms decay. Fixed setting on independent seed 4002: 2/2 isolated stories, 2/2 suffixes, 3/4 continuous probes (30-ms idle between 35-ms windows), both cuts 0/1 and restoration 1/1. One final punctuation burst missing. Training sees all adjacent events and event-word associations; recall is not novel story invention.
- `agreement40.py`: inspired by V27 factorized morphology. 24/24 unseen subject-action combinations with 22 individual pair associations. Gender/object ablations 0/4 each; restore 4/4. Word order and concatenation are explicit readout conventions; labels and training windows are engineered.
- `stream40.py`: freshly initialized 10k-cell V31-style audiovisual stream on the exact original training corpus. 40 records, 9,082 active cells, 409,849/480,000 changed new-bank weights, 12,361,678 update events. Base and bank and reduced chemistry checkpoint after record 32, continuation to 40; replay from 32 gives exact 4 arrays and 4 native-file hashes. No claim of end-to-end language or old 500k checkpoint migration. Story/grammar models are separate from this stream.
- `corpus/dataset/`: regenerated original V31 160k train, 20k dev, 20k test; split combination sets disjoint, 200k unique IDs and seeds. Historical training gzip SHA-256 matches exactly. `corpus/apex_bio_v27/stream31.py` is a recovered historical reference, not needed for the new pilot.

## Reproduction (Linux, Python 3 with NumPy, g++ OpenMP, eSpeak)
Run in this directory; existing engine `.so` is the exact tested Linux binary. To rebuild (binary hash may differ; native snapshots should only be loaded with trusted exact ABI/binary):

```
g++ -std=c++17 -O3 -fPIC -shared -fopenmp engine/deep_v38.cpp -o engine/deep_v38.so
python story40.py --seed 4001 --steps 350 --output /tmp/story4001.json
python story40.py --seed 4001 --steps 350 --inhibit 24 --tau 5 --output /tmp/inhib4001.json
python story40.py --seed 4001 --steps 350 --inhibit 24 --tau 2 --output /tmp/inhib2_4001.json
python story40.py --seed 4002 --steps 350 --inhibit 24 --tau 2 --full --output /tmp/inhib2_4002.json
python agreement40.py --seed 4011 --output /tmp/agreement4011.json
python stream40.py --stop 40 --mid 32 --output /tmp/direct40
python stream40.py --start 32 --stop 40 --resume /tmp/direct40/mid --output /tmp/resume40
python verify40.py
sha256sum -c SHA256SUMS
```
The archive includes raw spike traces, negative experiments, full corpus and raw native state, plus independent recorded-data verification. Native snapshots are trusted local artifacts: do not load modified or unauthenticated state. Continued training from the tested checkpoint uses `python stream40.py --start 40 --stop 80 --resume evidence/stream_direct/final --output /tmp/next80` and an unchanged binary/source/corpus.
