# Known Limitations

## Recognition

- The dynamic dataset workflow uses image-level splitting; it does not guarantee identity-, session-, or video-disjoint partitions.
- A default or historical threshold is not a security guarantee. Calibrate on authorized validation data and evaluate once on held-out test data.
- Face-model weights are not bundled and may be downloaded separately during first use.
- Recognition metrics do not measure liveness or presentation-attack resistance.

## PAD, deepfake, and liveness

- No trained PAD or deepfake checkpoint or labelled dataset is distributed.
- The head-movement check is a weak, replay-susceptible proxy, not a randomized challenge or certified liveness method.
- Missing required authenticity checks in the dashboard produce an inconclusive/rejected outcome; a successful source-code path is not a measured detector result.
- The experimental risk heuristic and Isolation Forest utility are not calibrated authentication evidence.

## Data, privacy, and operations

- Local datasets, databases, outputs, and checkpoints are excluded from Git; data inventory and model availability vary by machine.
- SQLite embeddings are sensitive biometric templates and are not encrypted at rest by the application.
- Performance, demographic effects, cross-dataset robustness, real-camera latency, and GPU speedup are not established by the repository.
- Academic literature review and final institutional report must be completed and cited separately; project documentation is not a substitute for those deliverables.
- This is a research prototype and should not be deployed as a production identity or access-control system.
