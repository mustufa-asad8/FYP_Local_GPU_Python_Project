"""Optional LOCAL GPU ArcFace/ResNet18 research baseline.

Commands:
  prepare --dataset raw/person/*.jpg --out aligned
  train --data aligned --checkpoint checkpoints/arcface.pt
  evaluate --data aligned --checkpoint checkpoints/arcface.pt --out outputs/arcface_eval

This *fine-tunes a ResNet18 face-embedding network* using ArcFace loss (unlike
pretrained buffalo_l template enrollment). Small datasets easily overfit.
Only research use with consent and held-out test photos.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from .core import FaceEngine, EnrollmentDB, save_json
from .data import discover_identity_dataset, split_person_images
from .evaluation import select_threshold_from_validation, summarize_attack_rows


def deps():
    """Import the optional PyTorch stack only when ArcFace work is requested."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader
    from torchvision import datasets, models, transforms
    return torch, nn, F, DataLoader, datasets, models, transforms


def model_parts(pretrained=False, dim=512, classes=2, scale=32., margin=.35):
    """Build the embedding backbone and class-margin layer used for training."""
    torch, nn, F, _, _, models, _ = deps()

    class Backbone(nn.Module):
        """Map an RGB face tensor to a normalized identity embedding."""

        def __init__(self):
            """Initialize ResNet18 and replace its classifier with an embedding head."""
            super().__init__()
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.net = models.resnet18(weights=weights)
            self.net.fc = nn.Linear(self.net.fc.in_features, dim)

        def forward(self, x):
            """Return unit-length embeddings for one batch of face images."""
            return F.normalize(self.net(x), p=2, dim=1)

    class ArcMargin(nn.Module):
        """Apply the additive angular margin used by the ArcFace objective."""

        def __init__(self):
            """Create the trainable class prototypes and margin parameters."""
            super().__init__()
            self.weight = nn.Parameter(torch.empty(classes, dim))
            nn.init.xavier_uniform_(self.weight)
            self.scale, self.margin = scale, margin

        def forward(self, vectors, labels):
            """Produce scaled logits with the margin applied to target classes."""
            cos = F.linear(F.normalize(vectors), F.normalize(self.weight)).clamp(-1+1e-6, 1-1e-6)
            sin = torch.sqrt((1 - cos.square()).clamp_min(1e-6))
            phi = cos * np.cos(self.margin) - sin * np.sin(self.margin)
            theta_cut = np.cos(np.pi - self.margin)
            phi = torch.where(cos > theta_cut, phi, cos - np.sin(np.pi-self.margin)*self.margin)
            onehot = F.one_hot(labels, num_classes=classes).to(dtype=cos.dtype)
            return self.scale * (onehot * phi + (1-onehot) * cos)

    return Backbone(), ArcMargin()


def transforms_for(train=False):
    """Create the normalized image pipeline with augmentation for training only."""
    _, _, _, _, _, _, transforms = deps()
    aug = [transforms.RandomHorizontalFlip(p=.5),
           transforms.ColorJitter(brightness=.12, contrast=.12)] if train else []
    return transforms.Compose([transforms.Resize((112,112)), *aug,
          transforms.ToTensor(), transforms.Normalize((.5,.5,.5),(.5,.5,.5))])


def prepare(dataset, out, gpu=False, seed=42, val_frac=.2, test_frac=.2, train_only=False):
    """Align dataset faces; optionally place every usable sample in training only."""
    import cv2
    source = Path(dataset).resolve(); output = Path(out).resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError('Aligned output must be OUTSIDE raw dataset root')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output folder must be empty. Use a new directory to prevent leakage.')
    engine = FaceEngine(use_gpu=gpu)
    identity_files = discover_identity_dataset(source)
    insufficient = {} if train_only else {
        person: len(paths) for person, paths in identity_files.items() if len(paths) < 3
    }
    if not train_only:
        identity_files = {person: paths for person, paths in identity_files.items() if len(paths) >= 3}
    if len(identity_files)<2:
        requirement = 'at least 2 identities' if train_only else '>=2 identities with >=3 images each'
        raise ValueError(f'Optional ArcFace fine-tuning needs {requirement}')
    errors = []; saved = {name: 0 for name in ('enroll','validation','test')}
    for person, paths in identity_files.items():
        groups = {'enroll': paths} if train_only else split_person_images(
            paths, seed, val_frac, test_frac, person)
        for split, photos in groups.items():
            folder = output / split / person
            for i, img_path in enumerate(photos):
                try:
                    img = cv2.imread(str(img_path))
                    if img is None: raise ValueError('Unreadable image')
                    face = engine.analyze(img)
                    if face.keypoints is not None:
                        from insightface.utils.face_align import norm_crop
                        crop = norm_crop(img, landmark=face.keypoints, image_size=112)
                    else:
                        crop = cv2.resize(face.crop_bgr, (112,112))
                    digest = hashlib.sha1(str(img_path).encode()).hexdigest()[:12]
                    folder.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(folder / f'{i:05d}_{digest}.jpg'), crop):
                        raise IOError('Could not save face crop')
                    saved[split] += 1
                except Exception as exc:
                    errors.append({'person':person,'split':split,'file':str(img_path),'error':str(exc)})
    result = {'raw_dataset':str(source),'aligned_root':str(output),'source_identities':len(identity_files),
              'skipped_identities_insufficient_photos':insufficient,
              'saved':saved,'errors':errors,'seed':seed,'training_only':train_only,
              'warning':('All usable images are assigned to training; this data has no independent validation or test set.'
                         if train_only else
                         'Image-level split only. Use session-disjoint split where possible. Check failed detections and duplicate captures.')}
    save_json(output/'prepare_report.json',result)
    if saved['enroll'] == 0: raise RuntimeError('No face crops extracted, check report')
    return result


def train(data, checkpoint, epochs=8, batch_size=32, lr=1e-4,
          dim=512, scale=32., margin=.35, workers=0, seed=42,
          pretrained=True, freeze_backbone=False, train_only=False):
    """Fine-tune ArcFace and select checkpoints by validation unless train-only is explicit."""
    torch, _, F, DataLoader, datasets, _, _ = deps()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    root=Path(data)
    train_set = datasets.ImageFolder(root/'enroll', transform=transforms_for(True))
    report_path = root / 'prepare_report.json'
    prepare_report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else {}
    if train_only and not prepare_report.get('training_only'):
        raise ValueError('Train-only mode requires data prepared with prepare --train-only')
    if not train_only and prepare_report.get('training_only'):
        raise ValueError('This data has no validation split; train with --train-only')
    validation_set = None if train_only else datasets.ImageFolder(
        root/'validation', transform=transforms_for(False))
    if len(train_set.classes) < 2: raise ValueError('ArcFace needs at least 2 valid identities')
    if validation_set is not None and validation_set.classes != train_set.classes:
        raise ValueError('Validation identities differ from training. Need >=3 usable photos per person.')
    if validation_set is not None and len(validation_set) < 2:
        raise ValueError('Need validation face crops')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone, margin_layer = model_parts(pretrained,dim,len(train_set.classes),scale,margin)
    if freeze_backbone:
        for name,param in backbone.net.named_parameters():
            if not name.startswith('fc.'): param.requires_grad_(False)
    backbone=backbone.to(device); margin_layer=margin_layer.to(device)
    params=list(filter(lambda p:p.requires_grad,backbone.parameters()))+list(margin_layer.parameters())
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=1e-4)
    loader=DataLoader(train_set,batch_size=batch_size,shuffle=True,num_workers=workers,pin_memory=(device.type=='cuda'))
    val_loader=None if validation_set is None else DataLoader(
        validation_set,batch_size=batch_size,shuffle=False,num_workers=workers)
    best=-1.; history=[]; checkpoint=Path(checkpoint)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    for ep in range(epochs):
        backbone.train();margin_layer.train();count=0;loss_total=0
        for images, y in loader:
            images=images.to(device);y=y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=margin_layer(backbone(images),y)
            loss=F.cross_entropy(logits,y)
            loss.backward();optimizer.step()
            loss_total += loss.item()*len(y);count += len(y)
        acc = None
        if val_loader is not None:
            backbone.eval();margin_layer.eval();right=0;n=0
            with torch.inference_mode():
                for images,y in val_loader:
                    features=backbone(images.to(device))
                    cosine=F.linear(F.normalize(features),F.normalize(margin_layer.weight))
                    pred=cosine.argmax(dim=1).cpu()
                    right += int((pred==y).sum().item()); n += len(y)
            acc=right/max(1,n)
        record={'epoch':ep+1,'train_loss':round(loss_total/max(1,count),5),
                'validation_closed_set_accuracy':None if acc is None else round(acc,5)}
        print(record,flush=True);history.append(record)
        if acc is None or acc>best:
            if acc is not None:
                best=acc
            torch.save({'backbone_state_dict':{k:v.detach().cpu() for k,v in backbone.state_dict().items()},
                        'margin_state_dict':{k:v.detach().cpu() for k,v in margin_layer.state_dict().items()},
                        'dim':dim,'scale':scale,'margin':margin,'class_names':train_set.classes,
                        'epoch':ep+1,'validation_closed_set_accuracy':acc,'training_only':train_only,
                        'initialized_from_imagenet':bool(pretrained)},checkpoint)
    result={'checkpoint':str(checkpoint.resolve()),'device':str(device),'train_count':len(train_set),
            'validation_count':0 if validation_set is None else len(validation_set),
            'classes':len(train_set.classes),'training_only':train_only,
            'best_validation_accuracy':None if train_only else best,'history':history,
            'important':('All available images were used for training; no independent validation or test metric is available.'
                         if train_only else
                         'ArcFace training accuracy does not establish unknown-person rejection or PAD security.')}
    save_json(checkpoint.with_suffix('.training.json'),result)
    return result


def evaluate(data, checkpoint, out, batch_size=64, target_far=.01):
    """Calibrate on validation crops and report held-out test comparisons."""
    torch, _, _, DataLoader, datasets, _, _ = deps()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    backbone,_=model_parts(False,int(saved['dim']),len(saved['class_names']),saved['scale'],saved['margin'])
    backbone.load_state_dict(saved['backbone_state_dict'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone=backbone.to(device).eval(); root=Path(data)
    def feature_group(split):
        """Extract model embeddings and identity labels for one prepared split."""
        src=root/split
        ds=datasets.ImageFolder(src,transform=transforms_for(False))
        if ds.classes!=saved['class_names']:
            raise ValueError(f'{split}: label set mismatch; require identity folders in every split')
        loader=DataLoader(ds,batch_size=batch_size,shuffle=False)
        vectors=[];labels=[];paths=[]
        with torch.inference_mode():
            cursor=0
            for images,indices in loader:
                out=backbone(images.to(device)).cpu().numpy()
                vectors.extend(out); labels.extend([ds.classes[i] for i in indices.numpy()])
                paths.extend([s[0] for s in ds.samples[cursor:cursor+len(indices)]])
                cursor+=len(indices)
        return list(zip(labels,vectors,paths))
    enrolled=feature_group('enroll')
    val=feature_group('validation');test=feature_group('test')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    db=EnrollmentDB(out/'arcface_templates.npz')
    if db.entries: raise FileExistsError('Output contains existing templates; use fresh --out')
    for name in sorted(set(x[0] for x in enrolled)):
        db.enroll(name,[np.asarray(v,dtype=np.float32) for label,v,_ in enrolled if label==name])
    identities=sorted(db.entries)
    if len(identities)<2:raise ValueError('Need at least two enrolled identities')
    def scores(items,split):
        """Build genuine and impostor similarity rows for calibration or testing."""
        g=[];i=[];rows=[]
        for name,emb,path in items:
            s=db.verify(name,emb,-1.)['similarity']
            g.append(s);rows.append({'split':split,'scenario':'genuine','actual_identity':name,
                                      'claimed_identity':name,'image_path':path,'similarity':s})
            for wrong in identities:
                if wrong==name:continue
                t=db.verify(wrong,emb,-1.)['similarity']
                i.append(t);rows.append({'split':split,'scenario':'impostor','actual_identity':name,
                                         'claimed_identity':wrong,'image_path':path,'similarity':t})
        return g,i,rows
    vg,vi,_=scores(val,'validation')
    calibration=select_threshold_from_validation(vg,vi,target_far)
    threshold=float(calibration['selected_threshold'])
    _,_,rows=scores(test,'test')
    for row in rows:row['accepted']=bool(row['similarity']>=threshold)
    with (out/'arcface_test_results.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['split','scenario','actual_identity','claimed_identity','image_path','similarity','accepted'])
        writer.writeheader();writer.writerows(rows)
    report=summarize_attack_rows(rows,threshold)
    report.update({'model':'fine-tuned ResNet18+ArcFace','initialized_from_imagenet':saved.get('initialized_from_imagenet',None),'classes':len(saved['class_names']),
                   'test_face_images':len(test),'calibration':calibration,'checkpoint':str(checkpoint),
                   'note':'Do not compare metrics across unequal splits. No live spoof/deepfake test performed.'})
    save_json(out/'arcface_test_summary.json',report)
    save_json(out/'calibration.json',calibration)
    return report



def infer(checkpoint, db_path, image, threshold, claimed_identity=None,
          raw_image=False, use_gpu=False):
    """Predict using the *same* trained embedding model and enrolled templates from evaluate.

    For --raw-image, InsightFace is only used for detection/alignment, while matching
    embeddings are produced by the trained ResNet18 ArcFace model.
    """
    import cv2
    torch, _, _, _, _, _, _ = deps()
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    backbone,_=model_parts(False,int(weights['dim']),len(weights['class_names']),
                           weights['scale'],weights['margin'])
    backbone.load_state_dict(weights['backbone_state_dict'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone=backbone.to(device).eval()
    bgr=cv2.imread(str(image))
    if bgr is None:raise FileNotFoundError(f'Image not readable: {image}')
    if raw_image:
        engine=FaceEngine(use_gpu=use_gpu)
        face=engine.analyze(bgr)
        if face.keypoints is not None:
            from insightface.utils.face_align import norm_crop
            bgr=norm_crop(bgr, landmark=face.keypoints, image_size=112)
        else:
            bgr=cv2.resize(face.crop_bgr,(112,112))
    from PIL import Image
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    tensor=transforms_for(False)(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        embedding=backbone(tensor)[0].cpu().numpy()
    db=EnrollmentDB(db_path)
    outcome=(db.verify(claimed_identity,embedding,float(threshold)) if claimed_identity
             else db.identify(embedding,float(threshold)))
    return {'model':'ResNet18 ArcFace fine-tuned','device':str(device),**outcome}


def main():
    """Parse and dispatch ArcFace preparation, training, evaluation, and inference."""
    p=argparse.ArgumentParser(description='Local GPU ArcFace fine-tuning pipeline')
    sub=p.add_subparsers(dest='task',required=True)
    pr=sub.add_parser('prepare');pr.add_argument('--dataset',required=True);pr.add_argument('--out',required=True)
    pr.add_argument('--gpu',action='store_true');pr.add_argument('--seed',type=int,default=42)
    pr.add_argument('--val-fraction',type=float,default=.2);pr.add_argument('--test-fraction',type=float,default=.2)
    pr.add_argument('--train-only',action='store_true',help='Use every image for training; do not create validation/test splits')
    tr=sub.add_parser('train');tr.add_argument('--data',required=True);tr.add_argument('--checkpoint',required=True)
    tr.add_argument('--epochs',type=int,default=8);tr.add_argument('--batch-size',type=int,default=32)
    tr.add_argument('--lr',type=float,default=1e-4);tr.add_argument('--seed',type=int,default=42)
    tr.add_argument('--workers',type=int,default=0);tr.add_argument('--freeze-backbone',action='store_true')
    tr.add_argument('--train-only',action='store_true',help='Train without validation; requires prepare --train-only')
    tr.add_argument('--no-imagenet',action='store_true',help='Skip ImageNet initial weights (no internet, usually worse results)')
    ev=sub.add_parser('evaluate');ev.add_argument('--data',required=True);ev.add_argument('--checkpoint',required=True)
    ev.add_argument('--out',required=True);ev.add_argument('--target-far',type=float,default=.01)
    pred=sub.add_parser('predict');pred.add_argument('--checkpoint',required=True)
    pred.add_argument('--db',required=True);pred.add_argument('--image',required=True)
    pred.add_argument('--threshold',type=float,required=True)
    pred.add_argument('--person',help='For 1:1 verification; omitted for 1:N identification')
    pred.add_argument('--raw-image',action='store_true',help='Detect/align using InsightFace first')
    pred.add_argument('--gpu',action='store_true',help='Use ONNX CUDA for raw-image detection')
    a=p.parse_args()
    if a.task=='prepare':res=prepare(a.dataset,a.out,a.gpu,a.seed,a.val_fraction,a.test_fraction,a.train_only)
    elif a.task=='train':res=train(a.data,a.checkpoint,a.epochs,a.batch_size,a.lr,
                                  workers=a.workers,seed=a.seed,freeze_backbone=a.freeze_backbone,
                                  pretrained=not a.no_imagenet,train_only=a.train_only)
    elif a.task=='evaluate':res=evaluate(a.data,a.checkpoint,a.out,target_far=a.target_far)
    else:res=infer(a.checkpoint,a.db,a.image,a.threshold,a.person,a.raw_image,a.gpu)
    print(json.dumps(res,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
