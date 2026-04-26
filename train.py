"""
train.py — Two-phase training for LFTT
=======================================
FIXES (only train.py and evaluate.py changed; dataset/model/utils untouched):
  [F1] find_data_root() — resolves the real data path before calling
       get_dataloaders(), handling all common Kaggle unzip layouts.
  [F2] _safe_get_dataloaders() — checks for 0-sample splits and raises
       a clear error instead of crashing inside WeightedRandomSampler.
  [F3] make_scaler() / autocast_ctx() — handles torch >= 2.3 API change
       for GradScaler; MPS/CPU get a no-op scaler automatically.

Usage:
    python train.py --data_dir chest_xray
    python train.py --data_dir chest_xray --batch_size 32 --epochs 30

Ablation flags (appends to outputs/ablation_results.csv):
    --no_pruning  --no_cross_attention  --no_dual_stream
    --global_only  --no_parameter_sharing
"""

import os, sys, csv, contextlib, argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
)

from model import LFTTModel
from dataset import get_dataloaders
from utils import (
    seed_everything, AverageMeter, CSVLogger, EarlyStopping,
    find_best_threshold, plot_train_val_loss, plot_val_accuracy,
)


# ── [F1] Path auto-detection ────────────────────────────────────────────────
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
                print(f"[train] Auto-detected data root: {child}")
                return str(child)
        for child in sorted(root.iterdir()):
            if child.is_dir():
                for gc in sorted(child.iterdir()):
                    if gc.is_dir() and valid(gc):
                        print(f"[train] Auto-detected data root: {gc}")
                        return str(gc)

    entries = ""
    if root.exists():
        entries = "\nContents of that path:\n" + "\n".join(
            f"  {p.name}" for p in sorted(root.iterdir())[:20])

    raise FileNotFoundError(
        f"\n[train] Cannot find chest X-ray data under '{given}'.\n"
        f"Expected:\n  <data_dir>/train/NORMAL/\n  <data_dir>/train/PNEUMONIA/\n\n"
        f"Kaggle tip:\n"
        f"  python train.py --data_dir chest_xray\n"
        f"  python train.py --data_dir chest_xray/chest_xray\n"
        + entries)


# ── [F2] Empty-dataset guard ────────────────────────────────────────────────
def _safe_get_dataloaders(**kw):
    """
    Peek at the train split size before building the sampler.
    Raises RuntimeError with a clear message if 0 images found,
    replacing the cryptic 'num_samples=0 ValueError' from WeightedRandomSampler.
    """
    from dataset import ChestXrayDataset, get_train_transforms
    train_dir = os.path.join(kw['data_dir'], 'train')
    probe = ChestXrayDataset(
        train_dir,
        transform=get_train_transforms(kw.get('img_size', 224)),
        in_channels=kw.get('in_channels', 1),
        use_clahe=kw.get('use_clahe', True),
    )
    if len(probe) == 0:
        raise RuntimeError(
            f"\n[train] 0 images found in '{train_dir}'.\n"
            f"  • Confirm NORMAL/ and PNEUMONIA/ sub-folders exist.\n"
            f"  • Confirm they contain .jpeg/.jpg/.png files.\n"
            f"  • Check --data_dir is pointing to the right place.\n")
    del probe
    return get_dataloaders(**kw)


# ── [F3] GradScaler / autocast shim ────────────────────────────────────────
_tv = tuple(int(x) for x in torch.__version__.split('.')[:2] if x.isdigit())

def make_scaler(device_type: str, enabled: bool):
    if not enabled:
        class _Noop:
            def scale(self, l):   return l
            def step(self, o):    o.step()
            def update(self):     pass
            def unscale_(self, o): pass
        return _Noop()
    if _tv >= (2, 3):
        return torch.amp.GradScaler(device_type)
    from torch.cuda.amp import GradScaler
    return GradScaler()

def autocast_ctx(device_type: str, enabled: bool):
    if not enabled:
        return contextlib.nullcontext()
    if _tv >= (2, 0):
        return torch.amp.autocast(device_type=device_type, enabled=True)
    from torch.cuda.amp import autocast
    return autocast(enabled=True)


# ── Device ──────────────────────────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        d = torch.device('cuda')
        print(f'[Device] GPU: {torch.cuda.get_device_name(0)}')
        return d, 'cuda'
    elif torch.backends.mps.is_available():
        print('[Device] Apple MPS  (AMP disabled — not supported on MPS)')
        return torch.device('mps'), 'mps'
    print('[Device] CPU')
    return torch.device('cpu'), 'cpu'


# ── Args ────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir',            type=str,   default='dataset')
    p.add_argument('--img_size',            type=int,   default=224)
    p.add_argument('--in_channels',         type=int,   default=1)
    p.add_argument('--num_workers',         type=int,   default=4)
    p.add_argument('--batch_size',          type=int,   default=16)
    p.add_argument('--lr',                  type=float, default=3e-4)
    p.add_argument('--epochs',              type=int,   default=30)
    p.add_argument('--phase1_epochs',       type=int,   default=5)
    p.add_argument('--patience',            type=int,   default=10)
    p.add_argument('--grad_clip',           type=float, default=1.0)
    p.add_argument('--seed',                type=int,   default=42)
    p.add_argument('--no_amp',              action='store_true')
    p.add_argument('--output_dir',          type=str,   default='outputs')
    p.add_argument('--no_pruning',          action='store_true')
    p.add_argument('--no_cross_attention',  action='store_true')
    p.add_argument('--no_dual_stream',      action='store_true')
    p.add_argument('--global_only',         action='store_true')
    p.add_argument('--no_parameter_sharing',action='store_true')
    return p.parse_args()


# ── Loss ─────────────────────────────────────────────────────────────────────
def build_criterion(class_counts, num_outputs, device):
    total = sum(class_counts)
    if num_outputs == 1:
        pw = torch.tensor([class_counts[0] / max(class_counts[1], 1)],
                          dtype=torch.float32, device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        print(f'[Loss] BCEWithLogitsLoss  pos_weight={pw.item():.3f}')
    else:
        w = torch.tensor([total / (2*c) if c > 0 else 1.0 for c in class_counts],
                         dtype=torch.float32, device=device)
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
        print(f'[Loss] CrossEntropyLoss  weights={[round(x,3) for x in w.tolist()]}')
    return crit


# ── Per-epoch metrics ────────────────────────────────────────────────────────
def epoch_metrics(labels, probs, thr=0.5):
    preds = (probs >= thr).astype(int)
    u = len(np.unique(labels))
    return dict(
        accuracy  = accuracy_score(labels, preds),
        precision = precision_score(labels, preds, zero_division=0),
        recall    = recall_score(labels, preds, zero_division=0),
        f1        = f1_score(labels, preds, zero_division=0),
        roc_auc   = roc_auc_score(labels, probs) if u > 1 else 0.5,
        pr_auc    = average_precision_score(labels, probs) if u > 1 else 0.0,
    )


# ── Train / eval loops ───────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, scaler,
                device, dtype, num_out, use_amp, grad_clip):
    model.train()
    lm = AverageMeter('loss')
    all_lbl, all_prob = [], []
    for imgs, lbls in tqdm(loader, desc='  Train', leave=False, dynamic_ncols=True):
        imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(dtype, use_amp):
            out = model(imgs)
            if num_out == 1:
                out  = out.squeeze(1)
                loss = criterion(out, lbls.float())
                prob = torch.sigmoid(out).detach().cpu().numpy()
            else:
                loss = criterion(out, lbls)
                prob = torch.softmax(out, 1)[:, 1].detach().cpu().numpy()
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer); scaler.update()
        lm.update(loss.item(), imgs.size(0))
        all_lbl.extend(lbls.cpu().numpy().tolist())
        all_prob.extend(prob.tolist())
    return lm.avg, np.array(all_lbl), np.array(all_prob)


@torch.no_grad()
def val_epoch(model, loader, criterion, device, dtype, num_out, use_amp):
    model.eval()
    lm = AverageMeter('val')
    all_lbl, all_prob = [], []
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
        with autocast_ctx(dtype, use_amp):
            out = model(imgs)
            if num_out == 1:
                out  = out.squeeze(1)
                loss = criterion(out, lbls.float())
                prob = torch.sigmoid(out).cpu().numpy()
            else:
                loss = criterion(out, lbls)
                prob = torch.softmax(out, 1)[:, 1].cpu().numpy()
        lm.update(loss.item(), imgs.size(0))
        all_lbl.extend(lbls.cpu().numpy().tolist())
        all_prob.extend(prob.tolist())
    return lm.avg, np.array(all_lbl), np.array(all_prob)


def save_ckpt(model, opt, epoch, metrics, path):
    torch.save(dict(epoch=epoch, model_state_dict=model.state_dict(),
                    optimizer_state_dict=opt.state_dict(), metrics=metrics), path)
    print(f'  [Checkpoint] → {path}')


# ── Phase runner ─────────────────────────────────────────────────────────────
def run_phase(name, n_ep, model, tl, vl, crit, opt, sch, scaler,
              device, dtype, num_out, use_amp, grad_clip,
              best_auc, best_ckpt, logger, history, stopper):
    print(f'\n{"="*60}\n  {name}  ({n_ep} epochs)\n{"="*60}')
    for _ in range(n_ep):
        ep = len(history) + 1
        print(f'\n[Epoch {ep}]  {name}')
        tl_, tlab, tprob = train_epoch(model, tl, crit, opt, scaler,
                                       device, dtype, num_out, use_amp, grad_clip)
        vl_, vlab, vprob = val_epoch(model, vl, crit, device, dtype, num_out, use_amp)
        sch.step()
        vm = epoch_metrics(vlab, vprob)
        row = dict(epoch=ep, phase=name,
                   train_loss=round(tl_, 5), val_loss=round(vl_, 5),
                   val_acc=round(vm['accuracy'], 5), val_f1=round(vm['f1'], 5),
                   val_roc_auc=round(vm['roc_auc'], 5), val_pr_auc=round(vm['pr_auc'], 5),
                   val_precision=round(vm['precision'], 5), val_recall=round(vm['recall'], 5),
                   lr=round(opt.param_groups[0]['lr'], 8))
        logger.log(row); history.append(row)
        print(f"  loss {tl_:.4f}→{vl_:.4f}  acc {vm['accuracy']:.4f}  "
              f"f1 {vm['f1']:.4f}  auc {vm['roc_auc']:.4f}  "
              f"lr {opt.param_groups[0]['lr']:.2e}")
        if vm['roc_auc'] > best_auc:
            best_auc = vm['roc_auc']
            save_ckpt(model, opt, ep, vm, best_ckpt)
        if stopper and stopper.step(vm['roc_auc']):
            print(f'  [EarlyStopping] epoch {ep}'); break
    return best_auc, history


# ── Ablation CSV ─────────────────────────────────────────────────────────────
def append_ablation(out_dir, args, best_row):
    path = Path(out_dir) / 'ablation_results.csv'
    fields = ['run_tag','no_pruning','no_cross_attention','no_dual_stream',
              'no_parameter_sharing','epochs_run','val_acc','val_f1',
              'val_roc_auc','val_pr_auc','val_precision','val_recall']
    tag = '_'.join(filter(None, [
        'no_prune'    if args.no_pruning           else '',
        'no_xattn'    if args.no_cross_attention   else '',
        'global_only' if (args.no_dual_stream or args.global_only) else '',
        'no_sharing'  if args.no_parameter_sharing else '',
    ])) or 'full'
    row = dict(run_tag=tag, no_pruning=args.no_pruning,
               no_cross_attention=args.no_cross_attention,
               no_dual_stream=args.no_dual_stream or args.global_only,
               no_parameter_sharing=args.no_parameter_sharing,
               epochs_run=best_row.get('epoch',''),
               val_acc=best_row.get('val_acc',''), val_f1=best_row.get('val_f1',''),
               val_roc_auc=best_row.get('val_roc_auc',''), val_pr_auc=best_row.get('val_pr_auc',''),
               val_precision=best_row.get('val_precision',''), val_recall=best_row.get('val_recall',''))
    write_hdr = not path.exists()
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_hdr: w.writeheader()
        w.writerow(row)
    print(f'  [Ablation] → {path}')


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    seed_everything(args.seed)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    device, dtype = get_device()
    use_amp = (dtype == 'cuda') and (not args.no_amp)
    if use_amp: print('[AMP] Mixed precision enabled')
    scaler = make_scaler('cuda' if use_amp else 'cpu', use_amp)

    # ── [F1] Resolve real data path ──
    print('\n[Data] Locating dataset...')
    try:
        real_dir = find_data_root(args.data_dir)
    except FileNotFoundError as e:
        print(e); sys.exit(1)

    # ── [F2] Build loaders with empty-split guard ──
    try:
        train_loader, val_loader, _ = _safe_get_dataloaders(
            data_dir=real_dir, img_size=args.img_size,
            batch_size=args.batch_size, num_workers=args.num_workers,
            in_channels=args.in_channels, use_clahe=True,
            use_balanced_sampler=True,
        )
    except (RuntimeError, FileNotFoundError) as e:
        print(e); sys.exit(1)

    # ── Model ──
    print('\n[Model] Building LFTT...')
    model = LFTTModel(
        img_size=args.img_size, in_channels=args.in_channels, num_classes=2,
        use_pruning       = not args.no_pruning,
        use_cross_attn    = not args.no_cross_attention,
        use_dual_stream   = not (args.no_dual_stream or args.global_only),
        use_param_sharing = not args.no_parameter_sharing,
    ).to(device)
    n = model.count_parameters()
    print(f'  Trainable: {n:,}  ({n/1e6:.2f}M)')

    model.eval()
    with torch.no_grad():
        num_outputs = model(torch.zeros(2, args.in_channels,
                                        args.img_size, args.img_size,
                                        device=device)).shape[-1]
    model.train()

    criterion = build_criterion(train_loader.dataset.class_counts, num_outputs, device)

    fields = ['epoch','phase','train_loss','val_loss','val_acc','val_f1',
              'val_roc_auc','val_pr_auc','val_precision','val_recall','lr']
    logger  = CSVLogger(str(out_dir/'training_history.csv'), fields)
    history, best_auc, best_ckpt = [], 0.0, str(out_dir/'best_model.pth')

    # ── Phase 1 — frozen backbone ──
    p1 = min(args.phase1_epochs, args.epochs)
    model.freeze_backbone()
    print(f'\n[Phase 1] Backbone frozen. '
          f'Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=1e-3, weight_decay=1e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=p1, eta_min=1e-5)
    best_auc, history = run_phase(
        'Phase-1 (Head)', p1, model, train_loader, val_loader,
        criterion, opt1, sch1, scaler, device, dtype,
        num_outputs, use_amp, args.grad_clip,
        best_auc, best_ckpt, logger, history, stopper=None)

    # ── Phase 2 — full fine-tune ──
    p2 = args.epochs - p1
    if p2 > 0:
        model.unfreeze_all()
        print(f'\n[Phase 2] Unfrozen. '
              f'Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
        opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=p2, eta_min=1e-6)
        best_auc, history = run_phase(
            'Phase-2 (Full)', p2, model, train_loader, val_loader,
            criterion, opt2, sch2, scaler, device, dtype,
            num_outputs, use_amp, args.grad_clip,
            best_auc, best_ckpt, logger, history,
            stopper=EarlyStopping(patience=args.patience, mode='max', delta=1e-4))

    # ── Post-training ──
    print('\n[Post-training] Saving outputs...')
    if history:
        best_row = max(history, key=lambda r: r['val_roc_auc'])
        pd.DataFrame([best_row]).to_csv(out_dir/'final_metrics.csv', index=False)
        print(f'\n[Best] Epoch {best_row["epoch"]}  '
              f'AUC={best_row["val_roc_auc"]:.4f}  '
              f'F1={best_row["val_f1"]:.4f}  Acc={best_row["val_acc"]:.4f}')
        append_ablation(out_dir, args, best_row)
    try:
        plot_train_val_loss(history, str(out_dir/'train_val_loss.png'))
        plot_val_accuracy(history,   str(out_dir/'val_accuracy.png'))
    except Exception as e:
        print(f'[Warning] Plot failed: {e}')
    print(f'\n[Done] → {out_dir}/   Best ckpt → {best_ckpt}')
    print(f'       Next: python evaluate.py --data_dir {args.data_dir} '
          f'--weights {best_ckpt}')


if __name__ == '__main__':
    main()