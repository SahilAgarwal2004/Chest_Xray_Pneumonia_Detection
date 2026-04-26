"""
utils.py — Helper utilities for LFTT training and evaluation
============================================================
Includes:
  - seed_everything: deterministic reproducibility
  - AverageMeter: running mean/std tracking
  - compute_metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC
  - CSVLogger: epoch-by-epoch CSV writing
  - EarlyStopping: patience-based stopping
  - plotting helpers (loss, accuracy, etc.)
"""

import os
import csv
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import matplotlib
matplotlib.use('Agg')  # headless
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, classification_report,
    brier_score_loss, log_loss
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"[Seed] Set all seeds to {seed}")


# ---------------------------------------------------------------------------
# Running average
# ---------------------------------------------------------------------------
class AverageMeter:
    """Tracks running average and sum — for loss/accuracy over batches."""
    def __init__(self, name: str = ''):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __repr__(self):
        return f"{self.name}: {self.avg:.4f}"


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------
def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.

    Args:
        labels: ground-truth binary labels (N,)
        preds:  predicted class labels at given threshold (N,)
        probs:  predicted probability for class 1 (N,)
        threshold: decision threshold (default 0.5)

    Returns:
        dict with acc, precision, recall, f1, roc_auc, pr_auc, brier
    """
    # Convert to int arrays
    labels = np.asarray(labels, dtype=int)
    preds  = np.asarray(probs >= threshold, dtype=int)

    acc   = accuracy_score(labels, preds)
    prec  = precision_score(labels, preds, zero_division=0)
    rec   = recall_score(labels, preds, zero_division=0)
    f1    = f1_score(labels, preds, zero_division=0)

    # AUC metrics (require probability scores)
    roc_auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.5
    pr_auc  = average_precision_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0
    brier   = brier_score_loss(labels, probs)

    return {
        'accuracy':  acc,
        'precision': prec,
        'recall':    rec,
        'f1':        f1,
        'roc_auc':   roc_auc,
        'pr_auc':    pr_auc,
        'brier':     brier,
    }


def find_best_threshold(labels: np.ndarray, probs: np.ndarray) -> Tuple[float, float]:
    """Find threshold that maximizes F1 score."""
    thresholds = np.linspace(0.01, 0.99, 199)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t, best_f1


# ---------------------------------------------------------------------------
# CSV Logger
# ---------------------------------------------------------------------------
class CSVLogger:
    """Writes epoch metrics to a CSV file, appending each epoch."""
    def __init__(self, filepath: str, fieldnames: List[str]):
        self.filepath = filepath
        self.fieldnames = fieldnames
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    def log(self, row: Dict):
        """Append one row to the CSV."""
        with open(self.filepath, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            # Fill missing keys with empty string
            full_row = {k: row.get(k, '') for k in self.fieldnames}
            writer.writerow(full_row)


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------
class EarlyStopping:
    """
    Monitor a metric and stop training when it stops improving.

    Args:
        patience: epochs to wait before stopping
        mode: 'min' (loss) or 'max' (accuracy/AUC)
        delta: minimum improvement to count as improvement
    """
    def __init__(self, patience: int = 10, mode: str = 'max', delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.best_val = None
        self.counter = 0
        self.should_stop = False

    def step(self, val: float) -> bool:
        """Returns True if training should stop."""
        if self.best_val is None:
            self.best_val = val
            return False

        improved = (self.mode == 'max' and val > self.best_val + self.delta) or \
                   (self.mode == 'min' and val < self.best_val - self.delta)

        if improved:
            self.best_val = val
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        return False


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def set_style():
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.dpi': 150,
    })


def plot_train_val_loss(history: List[Dict], save_path: str):
    """Plot training and validation loss curves."""
    set_style()
    epochs = [r['epoch'] for r in history]
    train_loss = [r['train_loss'] for r in history]
    val_loss   = [r['val_loss']   for r in history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_loss, label='Train Loss', color='#E15759', linewidth=2)
    ax.plot(epochs, val_loss,   label='Val Loss',   color='#4E79A7', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross-Entropy Loss')
    ax.set_title('Training and Validation Loss — LFTT')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_val_accuracy(history: List[Dict], save_path: str):
    """Plot validation accuracy over epochs."""
    set_style()
    epochs = [r['epoch']    for r in history]
    accs   = [r['val_acc']  for r in history]
    f1s    = [r['val_f1']   for r in history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, accs, label='Val Accuracy', color='#59A14F', linewidth=2)
    ax.plot(epochs, f1s,  label='Val F1',       color='#F28E2B', linewidth=2, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Score')
    ax.set_title('Validation Accuracy and F1 — LFTT')
    ax.set_ylim(0.5, 1.01)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_roc_curve(labels: np.ndarray, probs: np.ndarray,
                   roc_auc: float, save_path: str):
    """Plot ROC curve."""
    set_style()
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color='#E15759', linewidth=2,
            label=f'LFTT (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.fill_between(fpr, tpr, alpha=0.1, color='#E15759')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve — LFTT (Pneumonia Detection)')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_pr_curve(labels: np.ndarray, probs: np.ndarray,
                  pr_auc: float, save_path: str):
    """Plot Precision-Recall curve."""
    set_style()
    prec, rec, _ = precision_recall_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(rec, prec, color='#4E79A7', linewidth=2,
            label=f'LFTT (AP = {pr_auc:.4f})')
    ax.fill_between(rec, prec, alpha=0.1, color='#4E79A7')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve — LFTT')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_threshold_f1(labels: np.ndarray, probs: np.ndarray, save_path: str):
    """Plot F1 score vs decision threshold."""
    set_style()
    thresholds = np.linspace(0.01, 0.99, 199)
    f1_scores = []
    for t in thresholds:
        p = (probs >= t).astype(int)
        f1_scores.append(f1_score(labels, p, zero_division=0))

    best_idx = np.argmax(f1_scores)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(thresholds, f1_scores, color='#59A14F', linewidth=2)
    ax.axvline(thresholds[best_idx], color='red', linestyle='--',
               label=f'Best threshold = {thresholds[best_idx]:.2f} (F1={f1_scores[best_idx]:.4f})')
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('F1 Score')
    ax.set_title('F1 Score vs. Decision Threshold — LFTT')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_calibration_curve(labels: np.ndarray, probs: np.ndarray, save_path: str):
    """Plot calibration curve (reliability diagram)."""
    set_style()
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_means_prob = []
    bin_means_acc  = []
    bin_counts     = []

    for i in range(n_bins):
        mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
        if mask.sum() > 0:
            bin_means_prob.append(probs[mask].mean())
            bin_means_acc.append(labels[mask].mean())
            bin_counts.append(mask.sum())

    ece = sum(abs(p - a) * c for p, a, c in zip(bin_means_prob, bin_means_acc, bin_counts))
    ece /= max(len(labels), 1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect calibration')
    ax.plot(bin_means_prob, bin_means_acc, 'o-', color='#E15759', linewidth=2,
            markersize=8, label=f'LFTT (ECE={ece:.4f})')
    ax.bar(bin_means_prob, bin_means_acc, width=0.08, alpha=0.2, color='#E15759')
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title('Calibration Curve — LFTT')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray,
                          class_names: List[str], save_path: str):
    """Plot confusion matrix as heatmap."""
    set_style()
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix — LFTT')
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_metrics_dashboard(history: List[Dict], labels: np.ndarray,
                           probs: np.ndarray, save_path: str):
    """A 2×3 dashboard of key metrics."""
    set_style()
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle('LFTT — Training Metrics Dashboard', fontsize=16, fontweight='bold')

    epochs     = [r['epoch']     for r in history]
    train_loss = [r['train_loss'] for r in history]
    val_loss   = [r['val_loss']   for r in history]
    val_acc    = [r['val_acc']    for r in history]
    val_f1     = [r['val_f1']    for r in history]
    val_auc    = [r['val_roc_auc'] for r in history]

    # 1. Loss
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.plot(epochs, train_loss, label='Train', color='#E15759', lw=2)
    ax1.plot(epochs, val_loss,   label='Val',   color='#4E79A7', lw=2)
    ax1.set_title('Loss'); ax1.legend(); ax1.set_xlabel('Epoch')

    # 2. Accuracy & F1
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(epochs, val_acc, label='Accuracy', color='#59A14F', lw=2)
    ax2.plot(epochs, val_f1,  label='F1',       color='#F28E2B', lw=2, linestyle='--')
    ax2.set_title('Accuracy & F1'); ax2.legend(); ax2.set_xlabel('Epoch')

    # 3. ROC-AUC
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(epochs, val_auc, color='#76B7B2', lw=2)
    ax3.set_title('Val ROC-AUC'); ax3.set_xlabel('Epoch'); ax3.set_ylim(0.5, 1.01)

    # 4. ROC curve
    ax4 = fig.add_subplot(2, 3, 4)
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = roc_auc_score(labels, probs)
    ax4.plot(fpr, tpr, color='#E15759', lw=2, label=f'AUC={roc_auc:.4f}')
    ax4.plot([0,1],[0,1],'k--'); ax4.set_title('ROC Curve'); ax4.legend()

    # 5. PR curve
    ax5 = fig.add_subplot(2, 3, 5)
    prec_vals, rec_vals, _ = precision_recall_curve(labels, probs)
    pr_auc = average_precision_score(labels, probs)
    ax5.plot(rec_vals, prec_vals, color='#4E79A7', lw=2, label=f'AP={pr_auc:.4f}')
    ax5.set_title('Precision-Recall'); ax5.legend()

    # 6. Confusion matrix
    ax6 = fig.add_subplot(2, 3, 6)
    best_t, _ = find_best_threshold(labels, probs)
    preds = (probs >= best_t).astype(int)
    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax6,
                xticklabels=['NORMAL','PNEUMONIA'],
                yticklabels=['NORMAL','PNEUMONIA'])
    ax6.set_title(f'Confusion Matrix (t={best_t:.2f})')

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")


def generate_architecture_diagram(save_path: str):
    """Generate a clean architecture diagram using matplotlib."""
    set_style()
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    fig.patch.set_facecolor('#F8F9FA')

    def box(x, y, w, h, color, label, sublabel='', alpha=0.9, fontsize=9):
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='#333333',
                               linewidth=1.5, alpha=alpha)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2 + (0.15 if sublabel else 0),
                label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='#111111')
        if sublabel:
            ax.text(x + w/2, y + h/2 - 0.2, sublabel, ha='center', va='center',
                    fontsize=7, color='#444444')

    def arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=1.5))

    # Title
    ax.text(8, 9.5, 'LungFocus Token Transformer (LFTT) — Architecture',
            ha='center', va='center', fontsize=14, fontweight='bold', color='#1A3A5C')

    # ---- Stream A (top) ----
    ax.text(1.5, 8.8, 'Stream A: Global Context', ha='center', fontsize=10,
            color='#4E79A7', fontweight='bold')
    box(0.2, 7.8, 2.6, 0.7, '#D0E8F5', 'Chest X-Ray', '224×224×1 (grayscale)')
    arrow(1.5, 7.8, 1.5, 7.3)
    box(0.2, 6.5, 2.6, 0.7, '#AED6F1', 'Conv Stem', '3-layer + BlurPool → H/4')
    arrow(1.5, 6.5, 1.5, 6.0)
    box(0.2, 5.2, 2.6, 0.7, '#85C1E9', 'Overlap Patch Embed', 'stride=4 → N=196 tokens')

    # ---- Stream B (bottom) ----
    ax.text(1.5, 4.7, 'Stream B: Pulmonary Focus', ha='center', fontsize=10,
            color='#E15759', fontweight='bold')
    box(0.2, 3.8, 2.6, 0.7, '#FAD7D7', 'Lung Focus Generator', 'Spatial attn + query tokens')
    arrow(2.8, 3.8+0.35, 4.0, 3.8+0.35)  # horizontal to shared blocks

    # Both streams feed into shared blocks
    # Vertical connector for stream A
    arrow(2.8, 5.55, 4.0, 5.55)

    # ---- Shared Blocks ----
    ax.text(5.2, 7.5, 'Shared Processing', ha='center', fontsize=10,
            color='#59A14F', fontweight='bold')
    box(4.0, 4.8, 2.4, 1.4, '#D5F5E3', '4× Local Window\nAttn Blocks',
        'GEGLU FFN + LayerScale', fontsize=8)
    arrow(6.4, 5.55, 7.2, 5.55)
    box(7.2, 4.8, 2.0, 1.4, '#A9DFBF', 'Token Pruner', 'keep top 75%', fontsize=8)
    arrow(9.2, 5.55, 10.0, 5.55)
    box(10.0, 4.8, 2.2, 1.4, '#82E0AA', '2× Sparse Global\nAttn Blocks',
        'Relative pos bias', fontsize=8)

    # Focus tokens also enter at shared blocks (arrow from focus gen)
    ax.annotate('', xy=(4.0+1.2, 4.8), xytext=(1.5, 3.8+0.7),
                arrowprops=dict(arrowstyle='->', color='#E15759', lw=1.5, linestyle='dashed'))

    # ---- Cross-Stream Fusion ----
    arrow(12.2, 5.55, 13.0, 5.55)
    box(13.0, 4.8, 2.6, 1.4, '#F9E79F', 'Cross-Stream Fusion',
        'Cross-attn + Learned Gate', fontsize=8)

    # ---- Classifier Head ----
    arrow(14.3, 5.55, 14.3, 4.0)
    box(13.0, 3.2, 2.6, 0.7, '#FAD7A0', 'MLP Classifier Head', '2-layer + Dropout')
    arrow(14.3, 3.2, 14.3, 2.5)
    box(13.0, 1.8, 2.6, 0.7, '#F0B27A', 'Pneumonia Probability', 'softmax output')

    # ---- Legend ----
    legend_items = [
        ('#AED6F1', 'Global (Stream A)'),
        ('#FAD7D7', 'Focus (Stream B)'),
        ('#D5F5E3', 'Shared Transformer'),
        ('#F9E79F', 'Cross-Fusion'),
    ]
    for i, (color, label) in enumerate(legend_items):
        box(0.2 + i * 3.9, 0.3, 3.4, 0.5, color, label, fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {save_path}")