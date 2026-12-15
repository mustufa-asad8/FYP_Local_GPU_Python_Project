# Evaluation Protocol

## Evidence boundary

Automated software tests establish behavior for the tested code paths; they do not establish face-recognition accuracy, liveness, PAD/deepfake effectiveness, demographic fairness, or production security. Dataset images, model weights, and generated run outputs are not part of the repository, so each reported experiment must include its own provenance and run artifacts.

The checked-in automated suite passed **65 tests with 1 skipped** on 2026-12-15. The skipped case is not evidence of a real-camera or real-model evaluation.

## Recognition protocol

For a defensible verification or identification experiment:

1. Record dataset provenance, permitted use, collection/session context, and identity counts.
2. Create and preserve train/enrollment, validation, and test manifests. Keep related sessions or video frames in the same partition.
3. Run face detection and report valid, rejected, and failed images for each partition.
4. Select the similarity threshold using validation data only; never tune against the final test set.
5. Run the final test once with the selected threshold and preserve the command/configuration, seed, model/runtime version, provider, and output files.
6. State the task (verification or identification), positive-class convention, sample counts, and limitations.

The current dynamic workflow creates image-level splits. Its output must not be described as subject/session-independent unless the data construction independently guarantees that separation.

## Metrics

For binary verification decisions, report confusion counts first:

| Actual | Predicted match | Predicted non-match |
|---|---:|---:|
| Match | TP | FN |
| Non-match | FP | TN |

Then report:

- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP)
- Recall/sensitivity = TP / (TP + FN)
- Specificity = TN / (TN + FP)
- F1 = harmonic mean of precision and recall
- Balanced accuracy = (sensitivity + specificity) / 2
- FAR = FP / (FP + TN)
- FRR = FN / (FN + TP)

Use the implementation’s output convention and inspect its confusion-matrix labels before interpreting values. Report undefined metrics as undefined when a denominator is zero. Include threshold, class balance, number of identities, comparison counts, and partition protocol; accuracy alone can conceal class imbalance.

For PAD/deepfake classifiers, report each class’s confusion counts and class-specific attack errors. APCER/BPCER/ACER may be used when the capture protocol and definitions support them. Do not infer these measures from recognition-only experiments.

## Required reproducibility record

For each run, archive:

- non-identifying dataset manifest/version, provenance, license/consent basis, and split protocol;
- command, configuration, random seed, Python/package versions, model identifier/hash, and execution provider/device;
- detection failures, split counts, threshold-selection method, and final metrics;
- generated JSON/CSV reports and any limitations or protocol deviations.

Never publish participant images, embeddings, secret keys, or the local registry database as evaluation evidence.
