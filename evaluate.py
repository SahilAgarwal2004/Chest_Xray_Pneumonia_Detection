"""
evaluate.py — Full evaluation script for LFTT
==============================================
Loads best_model.pth, runs inference on test set, generates all report outputs.

Usage:
    python evaluate.py --data_dir chest_xray --weights outputs/best_model.pth

Outputs (in --output_dir, default 'outputs/'):
    confusion_matrix.png
    roc_curve.png
    pr_curve.png
    threshold_f1.png
    calibration_curve.png
    metrics_dashboard.png
    architecture_diagram.png
    predictions.csv
    class_report.csv
    final_metrics.csv  (overwritten with test metrics)

Fixes applied (matching train.py):
  [F1] find_data_root()         — same path auto-detection as train.py so
                                   --data_dir resolves identically in both scripts.
  [F2] _safe_get_dataloaders()  — same 0-sample guard; raises a clear error
                                   instead of crashing inside WeightedRandomSampler.
  [F3] num_workers safe clamp   — on MPS/CPU, DataLoader workers use
                                   multiprocessing which cannot pickle cv2.CLAHE.
                                   num_workers is forced to 0 on non-CUDA devices
                                   so the dataset __getitem__ runs in the main process
                                   and the lazy CLAHE object is never pickled.
  [F4] autocast_ctx shim        — handles torch >= 2.0 API; MPS/CPU get a
                                   no-op context automatically (same as train.py).
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import contextlib
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
)

from model import LFTTModel
from dataset import get_dataloaders
from utils import (
    seed_everything,
    compute_metrics,
    find_best_threshold,
    plot_roc_curve,
    plot_pr_curve,
    plot_threshold_f1,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_metrics_dashboard,
    generate_architecture_diagram,
)


# ── [F4] autocast shim (mirrors train.py exactly) ───────────────────────────
_tv = tuple(int(x) for x in torch.__version__.split('.')[:2] if x.isdigit())

def autocast_ctx(device_type: str, enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    if _tv >= (2, 0):
        return torch.amp.autocast(device_type=device_type, enabled=True)
    from torch.cuda.amp import autocast
    return autocast(enabled=True)


# ── [F1] Path auto-detection (identical to train.py) ────────────────────────
def find_data_root(given: str) -> str:
    """
    Walk up to 2 directory levels below `given` to find the folder that
    directly contains train/val/test with NORMAL/ PNEUMONIA/ inside.

    Handles these common Kaggle unzip layouts:
      <given>/train/NORMAL/             ← correct as-is
      <given>/chest_xray/train/...      ← one level nested
      <given>/chest_xray/chest_xray/... ← double-nested zip
    """
    root = Path(given).expanduser().resolve()

    def valid(p):
        for split in ('train', 'test'):
            for cls in ('NORMAL', 'PNEUMONIA'):
                if (p / split / cls).exists():
                    return True
        return False

    if valid(root):
        return str(root)

    if root.exists():
        for child in sorted(root.iterdir()):
            if child.is_dir() and valid(child):
                print(f"[evaluate] Auto-detected data root: {child}")
                return str(child)
        for child in sorted(root.iterdir()):
            if child.is_dir():
                for gc in sorted(child.iterdir()):
                    if gc.is_dir() and valid(gc):
                        print(f"[evaluate] Auto-detected data root: {gc}")
                        return str(gc)

    entries = ""
    if root.exists():
        entries = "\nContents of that path:\n" + "\n".join(
            f"  {p.name}" for p in sorted(root.iterdir())[:20])

    raise FileNotFoundError(
        f"\n[evaluate] Cannot find chest X-ray data under '{given}'.\n"
        f"Expected:\n  <data_dir>/train/NORMAL/\n  <data_dir>/train/PNEUMONIA/\n\n"
        f"Kaggle tip:\n"
        f"  python evaluate.py --data_dir chest_xray\n"
        f"  python evaluate.py --data_dir chest_xray/chest_xray\n"
        + entries)


# ── [F2] Empty-dataset guard (identical to train.py) ────────────────────────
def _safe_get_dataloaders(**kw):
    """
    Peek at the test split before building loaders.
    Raises RuntimeError with a clear message if 0 images found.
    """
    from dataset import ChestXrayDataset, get_val_transforms
    test_dir = os.path.join(kw['data_dir'], 'test')
    probe = ChestXrayDataset(
        test_dir,
        transform=get_val_transforms(kw.get('img_size', 224)),
        in_channels=kw.get('in_channels', 1),
        use_clahe=kw.get('use_clahe', True),
    )
    if len(probe) == 0:
        raise RuntimeError(
            f"\n[evaluate] 0 images found in '{test_dir}'.\n"
            f"  • Confirm NORMAL/ and PNEUMONIA/ sub-folders exist.\n"
            f"  • Confirm they contain .jpeg/.jpg/.png files.\n"
            f"  • Check --data_dir is pointing to the right place.\n")
    del probe
    return get_dataloaders(**kw)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description='Evaluate LFTT on test set')
    p.add_argument('--data_dir',    type=str, required=True)
    p.add_argument('--weights',     type=str, default='outputs/best_model.pth')
    p.add_argument('--output_dir',  type=str, default='outputs')
    p.add_argument('--batch_size',  type=int, default=16)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--img_size',    type=int, default=224)
    p.add_argument('--in_channels', type=int, default=1)
    p.add_argument('--seed',        type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_inference(model, loader, device, device_type):
    model.eval()
    all_labels, all_probs = [], []
    use_amp = (device_type == 'cuda')

    for batch in tqdm(loader, desc='Inference', dynamic_ncols=True):
        imgs, labels = batch[0], batch[1]
        imgs = imgs.to(device, non_blocking=True)

        with autocast_ctx(device_type, enabled=use_amp):
            logits = model(imgs)

        if logits.shape[-1] == 1:
            probs = torch.sigmoid(logits.squeeze(1)).cpu().numpy()
        else:
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

        all_labels.extend(labels.numpy().tolist())
        all_probs.extend(probs.tolist())

    return np.array(all_labels), np.array(all_probs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    seed_everything(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
        device_type = 'cuda'
        print(f'[Device] GPU: {torch.cuda.get_device_name(0)}')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        device_type = 'mps'
        print('[Device] Apple MPS  (AMP disabled — not supported on MPS)')
    else:
        device = torch.device('cpu')
        device_type = 'cpu'
        print('[Device] CPU')

    # ── [F3] Clamp num_workers to 0 on non-CUDA devices ──────────────────────
    # DataLoader workers use multiprocessing (fork/spawn), which requires
    # pickling the Dataset object. cv2.CLAHE (created lazily per-worker) is
    # not picklable on macOS spawn context. Using num_workers=0 runs loading
    # in the main process, completely avoiding the pickle path.
    if device_type != 'cuda' and args.num_workers > 0:
        print(f'[DataLoader] num_workers clamped 4→0 on {device_type.upper()} '
              f'(multiprocessing pickle limitation)')
        args.num_workers = 0

    # Weights check
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f'[ERROR] Weights not found: {weights_path}')
        print(f'        Run train.py first, or check --weights path.')
        sys.exit(1)

    # ── [F1] Resolve real data path ──────────────────────────────────────────
    print('\n[Data] Locating dataset...')
    try:
        real_dir = find_data_root(args.data_dir)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # ── [F2] Load test set with empty-split guard ────────────────────────────
    print('[Data] Loading test set...')
    try:
        _, _, test_loader = _safe_get_dataloaders(
            data_dir=real_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            in_channels=args.in_channels,
            use_clahe=True,
            use_balanced_sampler=False,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(e)
        sys.exit(1)

    # Load model
    print(f'\n[Model] Loading from {weights_path}...')
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)

    model = LFTTModel(
        img_size=args.img_size,
        in_channels=args.in_channels,
        num_classes=2,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    n = sum(p.numel() for p in model.parameters())
    print(f'  Total parameters: {n:,}  ({n/1e6:.2f}M)')
    if 'metrics' in ckpt:
        print(f'  Checkpoint epoch: {ckpt.get("epoch", "?")}  '
              f'Val AUC: {ckpt["metrics"].get("roc_auc", "?"):.4f}')

    # Inference
    print('\n[Inference] Running on test set...')
    labels, probs = run_inference(model, test_loader, device, device_type)

    # Best threshold
    best_t, best_f1 = find_best_threshold(labels, probs)
    preds = (probs >= best_t).astype(int)
    print(f'\n[Threshold] Best = {best_t:.2f}  (F1 = {best_f1:.4f})')

    # Metrics
    metrics = compute_metrics(labels, preds, probs, threshold=best_t)
    print('\n[Test Metrics]')
    for k, v in metrics.items():
        print(f'  {k:12s}: {v:.4f}')

    # --- predictions.csv ---
    pred_df = pd.DataFrame({
        'true_label':        labels,
        'pred_label':        preds,
        'prob_pneumonia':    probs,
        'true_class':        ['PNEUMONIA' if l == 1 else 'NORMAL' for l in labels],
        'pred_class':        ['PNEUMONIA' if p == 1 else 'NORMAL' for p in preds],
        'correct':           (labels == preds).astype(int),
    })
    pred_csv = out_dir / 'predictions.csv'
    pred_df.to_csv(pred_csv, index=False)
    print(f'\n[Saved] {pred_csv}')

    # --- class_report.csv ---
    report_dict = classification_report(
        labels, preds,
        target_names=['NORMAL', 'PNEUMONIA'],
        output_dict=True,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv = out_dir / 'class_report.csv'
    report_df.to_csv(report_csv)
    print(f'[Saved] {report_csv}')

    # --- final_metrics.csv (test) ---
    final_df = pd.DataFrame([{
        'split':        'test',
        'threshold':    round(best_t, 4),
        'accuracy':     round(metrics['accuracy'],  4),
        'precision':    round(metrics['precision'], 4),
        'recall':       round(metrics['recall'],    4),
        'f1':           round(metrics['f1'],        4),
        'roc_auc':      round(metrics['roc_auc'],   4),
        'pr_auc':       round(metrics['pr_auc'],    4),
        'brier':        round(metrics['brier'],     4),
        'n_samples':    len(labels),
        'n_normal':     int((labels == 0).sum()),
        'n_pneumonia':  int((labels == 1).sum()),
    }])
    final_csv = out_dir / 'final_metrics.csv'
    final_df.to_csv(final_csv, index=False)
    print(f'[Saved] {final_csv}')

    # --- Plots ---
    print('\n[Plots] Generating...')
    CLASS_NAMES = ['NORMAL', 'PNEUMONIA']

    plot_confusion_matrix(
        labels, preds, CLASS_NAMES,
        str(out_dir / 'confusion_matrix.png')
    )
    plot_roc_curve(
        labels, probs, metrics['roc_auc'],
        str(out_dir / 'roc_curve.png')
    )
    plot_pr_curve(
        labels, probs, metrics['pr_auc'],
        str(out_dir / 'pr_curve.png')
    )
    plot_threshold_f1(
        labels, probs,
        str(out_dir / 'threshold_f1.png')
    )
    plot_calibration_curve(
        labels, probs,
        str(out_dir / 'calibration_curve.png')
    )
    generate_architecture_diagram(
        str(out_dir / 'architecture_diagram.png')
    )

    # Dashboard needs history — load from training_history.csv if available
    history_csv = out_dir / 'training_history.csv'
    if history_csv.exists():
        history = pd.read_csv(history_csv).to_dict('records')
        plot_metrics_dashboard(
            history, labels, probs,
            str(out_dir / 'metrics_dashboard.png')
        )
    else:
        print('[Warning] training_history.csv not found — skipping dashboard.')

    print(f'\n[Done] All evaluation outputs saved to: {out_dir}/')
    print('\n[Summary]')
    print(f'  Accuracy  : {metrics["accuracy"]:.4f}')
    print(f'  F1        : {metrics["f1"]:.4f}')
    print(f'  ROC-AUC   : {metrics["roc_auc"]:.4f}')
    print(f'  PR-AUC    : {metrics["pr_auc"]:.4f}')
    print(f'  Precision : {metrics["precision"]:.4f}')
    print(f'  Recall    : {metrics["recall"]:.4f}')
    print(f'  Brier     : {metrics["brier"]:.4f}')


if __name__ == '__main__':
    main()