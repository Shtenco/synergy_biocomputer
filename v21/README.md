# APEX BIO V21: grounded retention and full dynamic checkpoint
Research continuation of V20; 500,000 eight-compartment conductance cells, 24M synaptic contact slots. A reduced engineering model, not human tissue or AGI.

## Verified results
- 19 V20 manifest entries verified. V20 parent checkpoint (16M bridge + 8M local weights) loaded exactly.
- Small 2,000-cell contrastive learning pilot: best 13/16, retained 12/16, shuffled 2/16, erased 0/16. Parameters selected on small diagnostic.
- Full 500,000-cell probe: eight paired presentations, eight independent sensory probes. Parent 5/8, updated 5/8; old 5/6 and new 0/2 in both. 14,909,053 bridge weights changed, 415,657 distinct spiking cells, 111,589,492 arrivals, 192 ms simulated in 266.19 s, zero invalid voltage steps. No improvement established. Direct input-mask nearest exemplar 8/8, so loss occurs along the sensory-to-auditory recall path.
- Streaming covariance vs batch: exact equality on 64,000 contacts, 24 presentations, 2,000 cells.
- Native dynamic snapshot includes cell state, synapses, glial fields, delayed spikes, traces and covariance accumulators. Small 2,000-cell round-trip exact. Full 500,000-cell round-trip: checkpoint at 4.3 ms, continuation to 10.1 ms, 1,201,140,056-byte snapshot, independent processes (4 vs 2 threads), exact final state SHA256 8d23046f75b170e88e2f860c7e3fa24f5a195c11f18bce7589d0d1c6c39196d2, both spike hashes and summary exact. This is a short calibration test, not sustained language training. Native ABI only, use trusted hash-verified files.
- Temporal pilot on 1,000 cells with sparse external diagnostic readout: 240 train, 60 dev, 120 test. Continuous 44/120, reset 41/120, wrong question 15/120, raw input control 55/120. Initially restored weights but retained homeostasis (52/120); corrected fresh frozen control 51/120. Local pretraining did not outperform controls.
- 100,000-situation V20 corpus retained, not fully trained. Grammar, autonomous hypothesis formation, free speech and far transfer remain unproved.

## Publication scope
The new C++ core and grounded probe are archived in this branch. Full reproducible local archive contains dependencies, additional programs, results, old/new weights, dataset and SHA256SUMS; large artifacts are not yet committed. Keep the V20 checkpoint and V21 experimental weights distinct. Build with C++17/OpenMP, Python NumPy/SciPy and espeak Russian voice. Full source archive and weights delivered separately. No main-branch change.

Next: separate invariant visual assemblies from bridge recall, train with local error-corrective plasticity and test retention over multiple novel concepts, implement genuine bidirectional regions and independent causal/grammar probes.
