# Dataset Report

**Audit date:** 2026-12-12

## Verified recognition inventory

- Historical source: `datasets/train`
- 1,687 image files
- 165 identity folders
- CASIA-WebFace source: `datasets/casia_webface`
- 490,623 image files
- 10,572 identity folders
- No independent validation/test split is bundled by the project evidence.
- CASIA-WebFace requires license/research-use verification and must not be merged into a generalization claim without an approved subject-disjoint protocol.
- Image-level splits must not be represented as subject/session-disjoint evaluation.

## Placeholder datasets

- `datasets/pad/{train,val,test}/{real,attack}`: no image data, `.gitkeep` only.
- `datasets/deepfake/{train,val,test}/{real,fake}`: no image data, `.gitkeep` only.
- `datasets/attack_audit`, `datasets/audit`: no approved attack captures.
- `datasets/enroll`, `datasets/validation`: placeholder or empty folders.

## Required protocol before training

- Obtain participant consent and dataset license authorization.
- Do not split frames from one recording, subject, or burst across partitions.
- Keep source-identity and session relationships in a manifest.
- Document resolutions, unreadable files, duplicates, and class imbalance.
- Preserve genuine, PAD attack, deepfake, and unknown-person scenarios separately.
