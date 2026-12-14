"""Image-folder discovery, manifest parsing, and deterministic dataset splitting."""

from __future__ import annotations

import csv
from pathlib import Path
from .core import IMAGE_EXTENSIONS, SCENARIOS, validate_identity_name

def resolve_manifest_image(manifest: Path, sample: str) -> Path:
    """Resolve relative sample paths against the manifest's containing folder."""
    item = Path(sample.strip())
    return item if item.is_absolute() else (manifest.parent / item).resolve()


def image_files(folder: str | Path) -> list[Path]:
    """Return readable-extension image paths; no CSV file is needed."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f'Image directory not found: {folder}')
    return sorted(x for x in folder.rglob('*') if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS)


def read_folder_samples(folder: str | Path) -> list[dict]:
    """Convert labeled scenario/person image folders to audit/validation rows.

    Layout: ROOT/<genuine|impostor|photo|replay|deepfake>/<claimed_identity>/*.jpg
    An impostor image should go beneath the claimed/enrolled identity's folder.
    Files in nested folders are allowed; paths are absolute for straightforward resolution.
    """
    root = Path(folder).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f'Folder not found: {root}')
    rows=[]
    for scenario_dir in sorted(root.iterdir()):
        if scenario_dir.name.startswith('.'):
            continue
        if not scenario_dir.is_dir():
            raise ValueError(f'Put images inside scenario/person folders; unexpected file: {scenario_dir}')
        scenario=scenario_dir.name.lower()
        if scenario not in SCENARIOS:
            raise ValueError(f'Unknown scenario folder {scenario_dir.name!r}; use {sorted(SCENARIOS)}')
        for identity_dir in sorted(scenario_dir.iterdir()):
            if not identity_dir.is_dir():
                raise ValueError(f'Images need a claimed identity folder, e.g. {root}/genuine/person01/photo.jpg')
            identity=identity_dir.name
            validate_identity_name(identity)
            for photo in image_files(identity_dir):
                rows.append({'sample_path':str(photo.resolve()),'claimed_identity':identity,
                             'scenario':scenario})
    if not rows:
        raise ValueError(f'No .jpg/.jpeg/.png/.bmp/.webp images found under {root}/scenario/person/')
    return rows


def read_manifest(manifest_path: str | Path) -> list[dict]:
    """Read either a CSV manifest or the equivalent scenario-folder structure."""
    manifest_path = Path(manifest_path)
    if manifest_path.is_dir():
        return read_folder_samples(manifest_path)
    with manifest_path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Manifest must contain at least one test row')
    mandatory = {'sample_path', 'claimed_identity', 'scenario'}
    if not mandatory.issubset(rows[0]):
        raise ValueError(f'CSV must contain {sorted(mandatory)}')
    for row in rows:
        row['scenario'] = row['scenario'].strip().lower()
        if row['scenario'] not in SCENARIOS:
            raise ValueError('Invalid scenario: '+row['scenario'])
    return rows


def discover_identity_dataset(root: str | Path) -> dict[str, list[Path]]:
    """Scan arbitrary ROOT/<identity>/**/<image> layouts without hard-coded labels."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f'Identity dataset root missing: {root}')
    mapping = {}
    for directory in sorted(root.iterdir()):
        if directory.name.startswith('.'):
            continue
        if directory.is_file():
            if directory.suffix.lower() in IMAGE_EXTENSIONS:
                raise ValueError('Images must be inside per-person identity folders, not dataset root')
            continue
        if not directory.is_dir():
            continue
        identity = directory.name
        validate_identity_name(identity)
        paths = image_files(directory)
        if paths:
            mapping[identity] = paths
    if not mapping:
        raise ValueError('No images found under ROOT/<identity>/*.jpg (also supports nested image folders)')
    return mapping


def split_person_images(paths: list[Path], seed: int=42,
                        validation_fraction: float=0.2, test_fraction: float=0.2,
                        identity: str='') -> dict[str, list[Path]]:
    """Use every supplied unique path, automatically adapting to uneven counts.

    1 image: enroll only (no possible held-out test).
    2 images: enroll + test (cannot calibrate threshold with that identity).
    >=3 images: at least one in each of enroll, validation and test.
    """
    import random
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError('Validation/test fractions must both be between 0 and 1')
    if validation_fraction + test_fraction >= 1:
        raise ValueError('validation_fraction + test_fraction must be < 1')
    ordered = sorted(set(Path(x) for x in paths))
    if not ordered:
        raise ValueError('No input images')
    random.Random(f'{seed}/{identity}').shuffle(ordered)
    n = len(ordered)
    if n == 1:
        return {'enroll': ordered, 'validation': [], 'test': []}
    if n == 2:
        return {'enroll': ordered[:1], 'validation': [], 'test': ordered[1:]}
    n_val = max(1, int(round(n * validation_fraction)))
    n_test = max(1, int(round(n * test_fraction)))
    if n_val+n_test >= n:
        n_val, n_test = 1, 1
    n_enroll = n-n_val-n_test
    assert n_enroll >= 1
    return {'enroll': ordered[:n_enroll],
            'validation': ordered[n_enroll:n_enroll+n_val],
            'test': ordered[n_enroll+n_val:]}

