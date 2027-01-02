# -*- coding: utf-8 -*-
"""
Face-recognition-pretrained CNNs (PyTorch) on the same Cohn-Kanade protocols as the Keras scripts.
Weights and third-party code live in third_party/ (see README).

  --task emotion : as run_cnn_emotion.py: 7 classes, n=902, subject-disjoint 5 folds, inner 15%
                   validation split, oversampled minority classes, flip TTA
  --task gender  : as run_cnn_gender.py: 2 classes, n=920, subject-disjoint 5 folds, subject-disjoint
                   inner validation, class weights, flip TTA, image- and subject-level metrics

  resnet18 : ResNet-18 pretrained on MS-Celeb-1M, 224x224
  lanet    : the same ResNet-18 and recipe, plus LA-Net's training losses (src/lanet.py)
  ddamfn   : DDAMFN++ (MixedFeatureNet pretrained on MS-Celeb-1M), 112x112, authors' SAM recipe

Usage: uv run --group torch python src/run_cnn_pretrained.py [--task gender] [--models resnet18 lanet ddamfn]
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn
from torchvision.models import resnet18

from dataset_utils import (
    EMOTION_LABELS,
    GENDER_LABELS,
    RESULTS_DIR,
    ROOT_DIR,
    compute_metrics,
    compute_subject_aggregated_metrics,
    load_ck_images,
    prepare_training_fold,
)
from lanet import LANetHead, mirror_index_68

THIRD_PARTY = os.path.join(ROOT_DIR, 'third_party')
RESNET_WEIGHTS = os.path.join(THIRD_PARTY, 'msceleb', 'resnet18_msceleb.pth')
# Legacy-format pickle that torch cannot load with weights_only=True. This exact file was inspected
# (it only rebuilds tensors in an OrderedDict), so it is pinned by hash.
RESNET_SHA256 = '734341508e3ddbcd181e40da0173cf2c77cd0de3bc2455715cc1b7f42a63a6f6'
DDAMFN_DIR = os.path.join(THIRD_PARTY, 'DDAMFN', 'DDAMFN++')

NAMES = {
    'resnet18': 'ResNet-18 MS-Celeb (224x224)',
    'lanet': 'LA-Net, ResNet-18 MS-Celeb (224x224)',
    'ddamfn': 'DDAMFN++ MS-Celeb (112x112)',
}
IMG_SIZE = {'resnet18': 224, 'lanet': 224, 'ddamfn': 112}
BATCH_SIZE, MAX_EPOCHS, WARMUP, PATIENCE = 64, 40, 12, 13
TASKS = {  # class names, label key, results file
    'emotion': (EMOTION_LABELS, 'y_emotion', 'cnn_pretrained_results.json'),
    'gender': (GENDER_LABELS, 'y_gender', 'cnn_pretrained_gender_results.json'),
}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ----------------------------------------------------------------- models

def load_resnet18_backbone():
    """Torchvision ResNet-18 returning 512-d features; the face-identity classifier is dropped."""
    with open(RESNET_WEIGHTS, 'rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != RESNET_SHA256:
        raise RuntimeError(f'{RESNET_WEIGHTS} is not the expected file (sha256 {digest})')
    state = torch.load(RESNET_WEIGHTS, map_location='cpu', weights_only=False)
    state = state.get('state_dict', state)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    net = resnet18()
    net.fc = nn.Identity()
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith('fc.')})  # strict
    return net


class ResNetFER(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = load_resnet18_backbone()
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat), feat


def load_pickled_module(path):
    """Load a whole-module pickle with the restricted unpickler: only torch layers and repo classes."""
    allowed = []
    for name in torch.serialization.get_unsafe_globals_in_checkpoint(path):
        module, _, attr = name.rpartition('.')
        if not (module.startswith('torch.nn.') or module == 'networks.MixedFeatureNet'):
            raise RuntimeError(f'Refusing to unpickle unexpected object {name} from {path}')
        allowed.append(getattr(__import__(module, fromlist=[attr]), attr))
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True)


def build_ddamfn(num_classes):
    if DDAMFN_DIR not in sys.path:
        sys.path.append(DDAMFN_DIR)  # append, so the clone cannot shadow anything installed
    from networks.DDAM import DDAMNet

    model = DDAMNet(num_class=num_classes, num_head=2, pretrained=False)
    pretrained = load_pickled_module(os.path.join(DDAMFN_DIR, 'pretrained', 'MFN_msceleb.pth'))
    backbone = nn.Sequential(*list(pretrained.children())[:-4])
    model.features.load_state_dict(backbone.state_dict())  # strict
    return model


def attention_loss(heads):
    """DDAMFN: push the attention heads apart (reciprocal of their mean squared difference)."""
    return 1.0 / (F.mse_loss(heads[0], heads[1]) + sys.float_info.epsilon)


# ----------------------------------------------------------------- data

def augment(images, landmarks, mirror, generator):
    """
    The benchmark's augmentation (flip, shift up to 6%, brightness, contrast) on a (n, 1, h, w)
    batch in [0, 1]. landmarks (n, 68, 2) in [-1, 1] move with the pixels.
    """
    n, _, h, w = images.shape
    rand = lambda *size: torch.rand(*size, generator=generator, device=images.device)
    sign = torch.where(rand(n) < 0.5, -1.0, 1.0)
    shift = (rand(n, 2) * 2 - 1) * 0.12  # 6% of the image in [-1, 1] units

    theta = torch.zeros(n, 2, 3, device=images.device)  # output -> input sampling grid
    theta[:, 0, 0] = sign
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = shift[:, 0]
    theta[:, 1, 2] = shift[:, 1]
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, align_corners=False)

    landmarks = landmarks - shift[:, None, :]  # x_out = sign * (x_in - shift)
    flipped = sign < 0
    landmarks = torch.where(flipped[:, None, None], landmarks[:, mirror] * landmarks.new_tensor([-1.0, 1.0]), landmarks)

    brightness = (rand(n, 1, 1, 1) * 2 - 1) * 0.10
    contrast = 0.85 + 0.30 * rand(n, 1, 1, 1)
    images = images + brightness
    mean = images.mean((2, 3), keepdim=True)
    return ((images - mean) * contrast + mean).clamp(0, 1), landmarks


def normalise(images):
    """Grayscale (n, 1, h, w) in [0, 1] to the ImageNet-normalised RGB the pretrained weights expect."""
    mean = images.new_tensor(MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(STD).view(1, 3, 1, 1)
    return (images.expand(-1, 3, -1, -1) - mean) / std


def random_erase(images, rng, p=0.5):
    """Blank a random 2-25% square (in place), as in the EAC / DDAMFN recipes."""
    n, _, h, w = images.shape
    for i in np.flatnonzero(rng.random(n) < p):
        side = int(np.sqrt(rng.uniform(0.02, 0.25) * h * w))
        y, x = rng.integers(0, h - side + 1), rng.integers(0, w - side + 1)
        images[i, :, y:y + side, x:x + side] = 0.0
    return images


# ----------------------------------------------------------------- training

@torch.no_grad()
def predict(model, images, tta=False):
    model.eval()
    probs = []
    for batch in images.split(128):
        x = normalise(batch)
        p = model(x)[0].softmax(1)
        if tta:
            p = 0.5 * (p + model(x.flip(3))[0].softmax(1))
        probs.append(p)
    return torch.cat(probs)


def train_fold(model_type, task, X, y, landmarks, groups, tr_full, seed, max_epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator(DEVICE).manual_seed(seed)

    y_np = y.cpu().numpy()
    num_classes = len(TASKS[task][0])
    if task == 'gender':  # gender is a property of the person, so validate on unseen people too
        inner = StratifiedGroupKFold(n_splits=6)
        tr_rel, val_rel = next(inner.split(tr_full, y_np[tr_full], groups[tr_full]))
        train_ids = tr_full[tr_rel]
        assert not set(groups[train_ids]) & set(groups[tr_full[val_rel]]), 'subject in train and validation'
        counts = np.bincount(y_np[train_ids], minlength=num_classes)
        weights = (len(train_ids) / (num_classes * counts[y_np[train_ids]])).astype(np.float32)
    else:
        tr_rel, val_rel = train_test_split(
            np.arange(len(tr_full)), test_size=0.15, random_state=seed, stratify=y_np[tr_full]
        )
        # Same oversampling as the Keras benchmark, applied to sample indices.
        train_ids, _, _, weights = prepare_training_fold(
            np.arange(len(y_np)), y_np, tr_full[tr_rel], imbalance_mode='oversample_smooth', use_aug=False, seed=seed
        )
    val_idx = torch.as_tensor(tr_full[val_rel], device=DEVICE)
    train_ids = torch.as_tensor(train_ids, device=DEVICE)
    weights = torch.as_tensor(weights, device=DEVICE)

    model = (build_ddamfn(num_classes) if model_type == 'ddamfn' else ResNetFER(num_classes)).to(DEVICE)
    extra = None
    if model_type == 'lanet':
        one_hot = F.one_hot(y, num_classes).float()  # only training rows are ever read
        extra = LANetHead(model.backbone, load_resnet18_backbone(), one_hot).to(DEVICE)
    params = [p for m in (model, extra) if m is not None for p in m.parameters() if p.requires_grad]

    if model_type == 'ddamfn':
        from sam import SAM

        optimizer = SAM(params, torch.optim.Adam, rho=0.05, adaptive=False, lr=5e-4)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    else:
        optimizer = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, 1.0, 0.0, total_iters=max_epochs)

    mirror = torch.as_tensor(mirror_index_68(), device=DEVICE)
    best_loss, best_state, best_epoch = np.inf, None, 0

    for epoch in range(max_epochs):
        model.train()
        if extra is not None:
            extra.train()
        order = torch.as_tensor(rng.permutation(len(train_ids)), device=DEVICE)
        for batch in order.split(BATCH_SIZE):
            if len(batch) < BATCH_SIZE // 2:  # too small for batch norm and K neighbours
                continue
            ids = train_ids[batch]
            images, points = augment(X[ids], landmarks[ids], mirror, generator)
            images = random_erase(normalise(images).clone(), rng)
            target, w = y[ids], weights[batch]

            def batch_loss():
                out = model(images)
                ce = F.cross_entropy(out[0], target, label_smoothing=0.05, reduction='none')
                loss = (ce * w).mean()
                if model_type == 'ddamfn':
                    loss = loss + 0.1 * attention_loss(out[2])
                if extra is not None:
                    loss = loss + extra(images, out[1], out[0], points, ids)
                return loss

            optimizer.zero_grad()
            batch_loss().backward()
            if model_type == 'ddamfn':  # SAM: second pass at the perturbed weights
                optimizer.first_step(zero_grad=True)
                batch_loss().backward()
                optimizer.second_step(zero_grad=True)
            else:
                optimizer.step()
        scheduler.step()

        val_loss = F.nll_loss(predict(model, X[val_idx]).clamp_min(1e-8).log(), y[val_idx]).item()
        if epoch >= min(WARMUP, max_epochs - 1):
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model


def run_cv(model_type, task='emotion', max_epochs=MAX_EPOCHS, seed=42):
    t_start = time.time()
    labels, y_key, _ = TASKS[task]
    binary = task == 'gender'
    data = load_ck_images(img_size=IMG_SIZE[model_type], crop_mode='tight', filter_7_emotions=task == 'emotion')
    y_np, groups = data[y_key], data['subjects']
    X = torch.from_numpy(data['X']).permute(0, 3, 1, 2).to(DEVICE)
    y = torch.from_numpy(y_np).to(DEVICE)
    landmarks = torch.from_numpy(data['landmarks']).to(DEVICE) * 2 - 1

    def metrics(idx, probs):
        return compute_metrics(
            y_np[idx], probs.argmax(1), list(range(len(labels))), labels,
            y_prob=probs[:, 1] if binary else None, binary=binary,
        )

    oof_probs = np.zeros((len(y_np), len(labels)), dtype=np.float32)
    folds, param_count = [], None
    splitter = StratifiedGroupKFold(n_splits=5)
    for fold_idx, (tr, te) in enumerate(splitter.split(data['X'], y_np, groups)):
        assert not set(groups[tr]) & set(groups[te]), 'subject in train and test'
        model = train_fold(model_type, task, X, y, landmarks, groups, tr, seed + fold_idx, max_epochs)
        param_count = param_count or sum(p.numel() for p in model.parameters())
        oof_probs[te] = predict(model, X[torch.as_tensor(te, device=DEVICE)], tta=True).cpu().numpy()
        m = metrics(te, oof_probs[te])
        folds.append(m)
        print(
            f'  [{NAMES[model_type]}] fold {fold_idx}: Acc={m["accuracy"]*100:.2f}% '
            f'BAcc={m["balanced_accuracy"]*100:.2f}% MacroF1={m["macro_f1"]:.4f}',
            flush=True,
        )

    res = metrics(np.arange(len(y_np)), oof_probs)
    keys = [('accuracy', 'fold_accs'), ('balanced_accuracy', 'fold_baccs'), ('macro_f1', 'fold_macro_f1s')]
    if binary:
        keys.append(('roc_auc', 'fold_aucs'))
        res['subject_level'] = compute_subject_aggregated_metrics(y_np, oof_probs[:, 1], groups)
    for key, fold_key in keys:
        res[fold_key] = [f[key] for f in folds]
        res[f'{key}_std'] = float(np.std(res[fold_key]))
    res['param_count'] = param_count
    res['elapsed_sec'] = time.time() - t_start
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=list(TASKS), default='emotion')
    parser.add_argument('--models', nargs='+', choices=list(NAMES), default=list(NAMES))
    parser.add_argument('--epochs', type=int, default=MAX_EPOCHS, help='maximum epochs per fold')
    parser.add_argument('--out', help='results JSON (default: one file per task in results/)')
    args = parser.parse_args(argv)
    args.out = args.out or os.path.join(RESULTS_DIR, TASKS[args.task][2])

    results = {}
    if os.path.exists(args.out):  # keep the models not run this time
        with open(args.out) as f:
            results = json.load(f)
    for model_type in args.models:
        res = run_cv(model_type, args.task, max_epochs=args.epochs)
        results[NAMES[model_type]] = res
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print(
            f'[{NAMES[model_type]}] Acc={res["accuracy"]*100:.2f}% (+/-{res["accuracy_std"]*100:.2f}) '
            f'BAcc={res["balanced_accuracy"]*100:.2f}% MacroF1={res["macro_f1"]:.4f} '
            f'({res["elapsed_sec"]/60:.1f} min)',
            flush=True,
        )
        if args.task == 'gender':
            s = res['subject_level']
            print(f'  subject level: Acc={s["accuracy"]*100:.2f}% BAcc={s["balanced_accuracy"]*100:.2f}% AUC={s["roc_auc"]:.4f}')


if __name__ == '__main__':
    main()
