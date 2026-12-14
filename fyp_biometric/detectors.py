"""Optional PAD and deepfake image-classifier training and inference."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from .core import IMAGE_EXTENSIONS, save_json

def _vision_deps():
    """Load optional PyTorch/torchvision modules with an actionable error."""
    try:
        import torch
        from PIL import Image
        from torch import nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, models, transforms
    except ImportError as exc:
        raise RuntimeError('Install CUDA-compatible torch and torchvision per README') from exc
    return torch, Image, nn, DataLoader, datasets, models, transforms


def build_binary_model(pretrained: bool = False):
    """Construct the two-class MobileNetV3-small PAD/deepfake architecture."""
    _, _, nn, _, _, models, _ = _vision_deps()
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    return model


def vision_transform(augment: bool = False):
    """Build the classifier's resize, augmentation, tensor, and normalization steps."""
    _, _, _, _, _, _, transforms = _vision_deps()
    ops = [transforms.Resize((224,224))]
    if augment:
        ops += [transforms.RandomHorizontalFlip(p=0.5), transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=(0.485,0.456,0.406),
                                                         std=(0.229,0.224,0.225))]
    return transforms.Compose(ops)


def train_binary_detector(kind: str, dataset_root: str | Path, checkpoint: str | Path,
                          epochs: int=3, batch_size: int=8, lr: float=0.001,
                          freeze_backbone: bool=True) -> dict:
    """Dataset train/{real,attack} and val/{real,attack} for PAD;
    train/{real,fake} and val/{real,fake} for deepfake. Images are FACE CROPS.
    """
    if kind not in ('pad', 'deepfake'):
        raise ValueError('kind must be pad or deepfake')
    torch, _, nn, DataLoader, datasets, _, _ = _vision_deps()
    root = Path(dataset_root)
    train = datasets.ImageFolder(root / 'train', transform=vision_transform(True))
    val = datasets.ImageFolder(root / 'val', transform=vision_transform(False))
    expected = {'attack','real'} if kind == 'pad' else {'fake','real'}
    if set(train.classes) != expected or train.classes != val.classes:
        raise ValueError(f'Expected matching classes: {sorted(expected)}; got train={train.classes}, val={val.classes}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_binary_model(pretrained=True)
    if freeze_backbone:
        for param in model.features.parameters(): param.requires_grad_(False)
    model = model.to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0)
    best_acc = -1.; history = []
    for epoch in range(epochs):
        model.train(); total_loss=0.; total=0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(images)
            loss = loss_fn(output, labels)
            loss.backward(); optimizer.step()
            total_loss += float(loss.item())*len(labels); total += len(labels)
        model.eval(); correct=0; n=0
        with torch.no_grad():
            for images, labels in val_loader:
                predictions = model(images.to(device)).argmax(dim=1).cpu()
                correct += int((predictions == labels).sum()); n += len(labels)
        val_acc = correct/n if n else 0
        stats = {'epoch':epoch+1, 'train_loss':round(total_loss/max(total,1),5), 'val_accuracy':round(val_acc,5)}
        history.append(stats); print(stats)
        if val_acc > best_acc:
            best_acc = val_acc
            output = Path(checkpoint); output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'state_dict':model.cpu().state_dict(), 'kind':kind,
                        'class_names':train.classes, 'backbone':'mobilenet_v3_small',
                        'validation_accuracy':val_acc}, output)
            model.to(device)
    result = {'kind':kind, 'checkpoint':str(checkpoint), 'device':str(device),
              'train_samples':len(train), 'val_samples':len(val),
              'best_validation_accuracy':best_acc, 'history':history,
              'warning':'Accuracy is dataset-specific. Test on identity/video-disjoint unseen data.'}
    save_json(Path(checkpoint).with_suffix('.training.json'), result)
    return result


class BinaryDetector:
    """Load a trained binary checkpoint once and reuse it for crop predictions."""

    def __init__(self, checkpoint_path: str | Path, use_gpu: bool | None = None):
        """Validate checkpoint metadata and initialize inference on CPU or CUDA."""
        torch, _, _, _, _, _, _ = _vision_deps()
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        self.kind = checkpoint['kind']
        self.class_names = checkpoint['class_names']
        expected = {'attack','real'} if self.kind == 'pad' else {'fake','real'}
        if set(self.class_names) != expected:
            raise ValueError('Checkpoint classes do not match claimed detector type')
        self.model = build_binary_model(pretrained=False)
        self.model.load_state_dict(checkpoint['state_dict'])
        if use_gpu is None:
            use_gpu = torch.cuda.is_available()
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        if use_gpu and self.device.type != 'cuda':
            raise RuntimeError('Requested CUDA detector inference but torch.cuda.is_available() is False')
        self.model.eval().to(self.device)
        self.transform = vision_transform(False)
        self.torch = torch

    def predict_crop(self, crop_bgr: np.ndarray) -> dict:
        """Return the predicted class and probability of an attack/fake label."""
        import cv2
        _, Image, _, _, _, _, _ = _vision_deps()
        if crop_bgr is None or crop_bgr.size == 0:
            raise ValueError('Face crop empty')
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        inputs = self.transform(image).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            probs = self.torch.softmax(self.model(inputs), dim=1)[0].cpu().numpy()
        attack_label = 'attack' if self.kind == 'pad' else 'fake'
        confidence_attack = float(probs[self.class_names.index(attack_label)])
        return {'detector':self.kind, 'attack_probability':round(confidence_attack,6),
                'predicted_class':self.class_names[int(np.argmax(probs))]}


def evaluate_binary_detector(checkpoint: str | Path, test_root: str | Path, out: str | Path) -> dict:
    """Evaluate both labeled test classes and persist metrics and per-image results."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    detector = BinaryDetector(checkpoint)
    attack_class = 'attack' if detector.kind=='pad' else 'fake'
    ground_truth, predictions, details = [], [], []
    for category in detector.class_names:
        images = sorted(p for p in (Path(test_root)/category).rglob('*') if p.suffix.lower() in IMAGE_EXTENSIONS)
        for path in images:
            import cv2
            bgr = cv2.imread(str(path))
            if bgr is None: continue
            pred = detector.predict_crop(bgr)
            gt = int(category == attack_class)
            predicted = int(pred['predicted_class'] == attack_class)
            ground_truth.append(gt); predictions.append(predicted)
            details.append({'path':str(path), 'true':category, **pred})
    if not ground_truth or len(set(ground_truth)) < 2:
        raise ValueError('Need unseen test images from BOTH classes')
    p,r,f,_ = precision_recall_fscore_support(ground_truth,predictions, average='binary', zero_division=0)
    report = {'kind':detector.kind,'count':len(ground_truth),
              'accuracy':float(accuracy_score(ground_truth,predictions)),
              'attack_precision':float(p), 'attack_recall':float(r), 'attack_f1':float(f),
              'confusion_matrix_rows_true_0_1':confusion_matrix(ground_truth,predictions,labels=[0,1]).tolist(),
              'results':details}
    save_json(out, report)
    return {k:v for k,v in report.items() if k != 'results'}
