# APEX BIO V17: developmental learning audit
Date: 2026-12-06. Base: V16.2, 500,000 five-compartment HH-inspired cells, 16,000,000 trainable sensory-to-auditory contacts.
## Verified progress
- V16.2 completed: held-out scenes 5/6, erased weights 0/6; 469,810 spiking cells. Two V16 training programs have been archived in this branch.
- Continued learning: original checkpoint reused, 16 balanced additional presentations. Paired held-out scenes: original 10/12, continued 9/12. Retain both snapshots; no claim of improvement.
- Motor pilot: 800,832 sparse local LMS contacts; predicted log-STFT magnitudes converted to waveform by iterative phase reconstruction. TTS teacher only; no template playback in motor inference.
- On six held-out items, closest independent acoustic spectrum: imitation 6/6, visual-cued output 5/6, silenced input 1/6, shuffled teacher 0/6. This is NOT human intelligibility or novel phoneme generation.
- Spoken isolated-word cue to arbitrary learned fact: 4/12 before, 12/12 after; changed fact 4/4, unchanged 8/8. Learned external readout, not integrated biophysical working memory or dialogue.
- Numerical comparisons from HH visual activity: 64/132 within training range, 42/174 extrapolation to counts 5-6; shuffled labels 53/132 and 76/174 respectively, majority baselines 54/132 and 81/174. Numerical extrapolation failed.
## Scope
This is a research audit, not AGI. The physical kernel is a simplified model, not living neurons or a full human cortical model. Stage labels refer to developmental test objectives, not attained child-level intelligence. External sequencing, sensory feature extraction, motor phase reconstruction, labels and readouts remain. Full V17 code and checkpoints must be archived separately; this document records validated results, not a complete release.
