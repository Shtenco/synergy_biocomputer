# V58 — episode-conditioned electrochemical planning

Part of the [electrochemical intelligence hypothesis](../../docs/ELECTROCHEMICAL_INTELLIGENCE.md). See [summary.json](summary.json). Original approximate V45 solver unchanged; two 10,000-cell networks, 80,000 compartments each. Learned episode-to-goal association drives the historical engineered V44/V35 planner and four-word readout. Four transition and four episode observations per seed, in addition to engineered construction. No host choice of intermediate goal/action. Local known-family task, not unrestricted language, complete historical integration or a Transformer comparison.

Full separately distributed archive: SYNERGY_V58_CONTEXT_MEMORY.zip, SHA-256 cfc2828fecfd92ac34dc7a551df528cbc9371a10d63b685694ad0fa295376912. It contains the original engine, source dependencies, checkpoints, traces, independent recount and integrity manifest. Only the compact summary and protocol are published here, not the binary archive. Reproduce from a trusted extracted copy, preserving original evidence:
```sh
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python verify58.py
python context58.py --seed 58111 --out new58111
python replay58.py new58111
python continual58.py new58111
```
Repeat on 58121. V57 long checkpoint was unavailable; V58 is a separate integration experiment.
