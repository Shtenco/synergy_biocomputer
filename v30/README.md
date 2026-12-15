# V30 — delayed causal learning and episodic consolidation

Recovery branch from the byte-verified V28 archive (80 manifest entries), not the unrecovered V29 implementation. V30 tested on 4,000/4,200 eight-compartment neurons; no new 500,000-cell run.

The new extension associates previously measured physical spike activity with later observed activity. Add trace30 (vector<float>) and pending30 (bool, initially false) to the V28 F27Link struct and append delayed30.inc to the original solver. Window boundaries and retention 0.9 are engineered. Complete build, driver code, raw results, graph weights, and original V28 archive are in the separately delivered release.

Measured results:
- Seeds 3001/3002: fast memory 24/24, consolidated memory 24/24, simultaneous-only control 0/24. Unknown mechanism: 6/6 abstentions. Five cut/replay controls: each 0/6 strict. Continuous 30ms gaps: 11/12.
- Seeds 3010/3011: transfer to a new object after 0/1/2/3 observations of its mechanism: 0/2/4/6 correct outcomes out of six, with abstention on unknown cases. Old tests 24/24 before and after. 18,688 previous contacts per topology unchanged; 768 added. Mixed continuous test 8/12.
- Zero invalid compartment steps in all four completed runs.

Engineered semantic groups and conjunctions; fixed diagnostic verbalizer, not learned free speech. No autonomous question generation, unrestricted causal induction, or validated full dynamic checkpoint for the new graph. The first two unsuccessful pilots remain in the local archive. Large archives and test drivers have not been uploaded in this commit.