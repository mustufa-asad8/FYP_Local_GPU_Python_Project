# Dataset Policy and Inventory

## Repository inventory

Face images and trained model files are not distributed in this repository. Dataset contents, databases, checkpoints, and experiment outputs are excluded from Git so biometric or otherwise private material is not accidentally published.

Consequently, a dataset count or performance result from one local machine is not a reproducible property of this checkout. Generate an inventory and experiment report on the machine that holds the authorized data, and retain the data provenance and protocol with those results.

## Alignment with the mid-year report

The report identifies CASIA-FASD, Replay-Attack, OULU-NPU/SiW, FaceForensics++, Celeb-DF v2, and UniAttackData+ as candidate sources for PAD, liveness, and deepfake work. They are not bundled here, and access may require a request or license. Verify permission and the intended use before download, preprocessing, or training.

CASIA-WebFace, available as a local recognition dataset in this project, is distinct from CASIA-FASD. CASIA-WebFace supports identity-recognition experiments; its presence does not provide PAD labels or evidence of spoof detection.

The application supports dynamically discovered identity folders:

```text
datasets/custom_faces/
  identity_001/
    capture_01.jpg
    capture_02.jpg
  identity_002/
    capture_01.jpg
    capture_02.jpg
```

PAD and deepfake workflows use separate labels and train/validation/test partitions:

```text
datasets/pad/{train,val,test}/{real,attack}/
datasets/deepfake/{train,val,test}/{real,fake}/
```

Create these folders when running the corresponding experiment; empty placeholder trees are not included.

## Data governance

Before using any dataset:

- verify its license and permitted research, model-training, and redistribution uses;
- obtain informed consent for newly collected participant data and controlled attack recordings;
- limit access to raw images, embeddings, identifiers, and run outputs;
- document provenance, collection context, preprocessing, exclusions, label definitions, and retention;
- keep the public experiment manifest free of direct identifiers and biometric values.

Availability of a dataset path does not establish that its contents are licensed, representative, consented, or suitable for a particular claim.

## Evaluation partitioning

Do not split near-identical images, frames from the same recording, or burst captures across train, validation, and test partitions. The current dynamic recognition workflow partitions at image level; it does not provide a subject/session-disjoint guarantee. For generalization claims, construct and document a subject- or session-disjoint protocol outside that assumption.

Keep PAD, deepfake, genuine, impostor, unknown-person, and attack scenarios distinguishable. Use validation data for model/threshold selection and reserve test data for final reporting. Record counts by identity, session, class, split, and failed detection, without exposing participant identity.
