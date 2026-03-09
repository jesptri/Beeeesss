"""Optuna hyperparameter search for Beeeesss.

Design
------
* 5 parameters around the current best config (lr_backbone, lr_head,
  weight_decay, aug_alpha, focal_gamma).
* Each trial runs for EPOCHS_PER_TRIAL epochs (default 15, ~15 min on Kaggle).
* MedianPruner kills trials whose val_f1 falls below the median of completed
  trials at the same epoch, starting from epoch 7 (post-warmup signal).
* The first trial reproduces the current best config exactly (baseline).
* Results are stored in a SQLite file so the study can be interrupted and
  resumed with --load-existing.

Usage
-----
# Kaggle (set DATA_DIR to your balanced dataset root):
    python src/optuna_search.py \\
        --data-dir /kaggle/input/datasets/omaloo/balanced-bee-dataset/data_balanced \\
        --out-dir  /kaggle/working

# Local (adjust path accordingly):
    python src/optuna_search.py --data-dir /path/to/data_balanced


# Inspect results interactively (install optuna-dashboard first):
    optuna-dashboard sqlite:///optuna_bee.db
"""
from __future__ import annotations

import argparse
import copy
import gc
import sys
from pathlib import Path

import optuna
import torch
import torch.nn as nn
import yaml
from torchvision.models import resnet50, ResNet50_Weights

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "src"))

from trainer import BeeTrainer, _EMA  # noqa: E402

# ── Defaults (override via CLI) ───────────────────────────────────────────────
EPOCHS_PER_TRIAL = 15   # ~15 min on Kaggle P100; val_f1 is stable by epoch 10
N_TRIALS = 15           # ~5 free + ~10 with pruning → expect ~40 % pruned


# ── Config factory ────────────────────────────────────────────────────────────

def build_base_cfg(data_dir: Path, out_dir: Path) -> dict:
    """Load default YAML and apply the same Kaggle overrides as kaggle_train."""
    with open(REPO_DIR / "config" / "default.yaml") as f:
        cfg = yaml.safe_load(f)

    # Paths
    cfg["data"]["train_csv"] = str(data_dir / "train.csv")
    cfg["data"]["test_csv"]  = str(data_dir / "test.csv")
    cfg["data"]["root_dir"]  = str(data_dir)
    cfg["data"]["test_dir"]  = str(data_dir / "test")
    cfg["output"]["save_dir"]        = str(out_dir / "optuna_ckpt")
    cfg["output"]["submission_path"] = str(out_dir / "submission.csv")

    # Fixed knobs matching the best run so far
    cfg["training"]["batch_size"]           = 32
    cfg["training"]["workers"]              = 4
    cfg["loss"]["name"]                     = "focal"
    cfg["scheduler"]["warmup_epochs"]       = 5
    cfg["scheduler"]["warmup_start_factor"] = 0.1
    cfg["ema"]                              = {"enabled": True, "decay": 0.999}

    # No checkpointing during search (saves time and disk)
    cfg["output"]["save_best"]        = False
    cfg["output"]["checkpoint_every"] = 0

    return cfg


# ── Objective ─────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial, base_cfg: dict, n_epochs: int) -> float:
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["epochs"] = n_epochs

    # ── Search space ─────────────────────────────────────────────────────────
    # Ranges centred on the current best: lr_b=1e-4, lr_h=1e-3, wd=1e-4,
    # aug=0.4, gamma=2.0 — trial 0 (enqueued baseline) reproduces them exactly.
    cfg["optimizer"]["lr_backbone"] = trial.suggest_float(
        "lr_backbone", 3e-5, 5e-4, log=True
    )
    cfg["optimizer"]["lr_head"] = trial.suggest_float(
        "lr_head", 3e-4, 5e-3, log=True
    )
    cfg["optimizer"]["weight_decay"] = trial.suggest_float(
        "weight_decay", 1e-5, 1e-3, log=True
    )
    # One alpha for both MixUp and CutMix — reduces the search dimension while
    # still covering the meaningful range.
    aug_alpha = trial.suggest_float("aug_alpha", 0.2, 0.7)
    cfg["augmentation"]["mixup_alpha"]  = aug_alpha
    cfg["augmentation"]["cutmix_alpha"] = aug_alpha

    cfg["loss"]["focal_gamma"] = trial.suggest_float("focal_gamma", 1.5, 3.0)

    # ── Model ─────────────────────────────────────────────────────────────────
    num_classes = cfg["data"]["num_classes"]
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # ── Manual epoch loop – lets Optuna prune between epochs ──────────────────
    trainer = BeeTrainer(model, cfg)
    trainer._build_dataloaders()
    trainer._build_optimizer()
    trainer._build_scheduler()
    trainer._build_criterion()
    trainer._build_batch_augs()
    trainer._ema = _EMA(trainer.model, decay=cfg["ema"]["decay"])

    best_val_f1 = 0.0
    try:
        for epoch in range(n_epochs):
            trainer._train_epoch()
            _, val_f1 = trainer._val_epoch()

            if trainer.scheduler is not None:
                trainer.scheduler.step()

            best_val_f1 = max(best_val_f1, val_f1)

            # Report intermediate value and check pruning
            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
    finally:
        # Explicitly free CUDA memory before the next trial
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return best_val_f1


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna search for Beeeesss")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/kaggle/input/datasets/omaloo/balanced-bee-dataset/data_balanced"),
        help="Root directory of the balanced dataset",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/kaggle/working"),
        help="Directory for the SQLite study DB and any checkpoints",
    )
    parser.add_argument(
        "--n-trials", type=int, default=N_TRIALS,
        help="Total number of Optuna trials (default: %(default)s)",
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS_PER_TRIAL,
        help="Epochs per trial (default: %(default)s, ~%(default)s min on Kaggle)",
    )
    parser.add_argument(
        "--load-existing", action="store_true",
        help="Resume an existing study from the SQLite DB instead of creating a new one",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.out_dir / "optuna_bee.db"

    base_cfg = build_base_cfg(args.data_dir, args.out_dir)

    # ── Pruner ────────────────────────────────────────────────────────────────
    # MedianPruner: after n_startup_trials complete trials exist, kill any trial
    # whose val_f1 at epoch e is below the median of all completed trials at e.
    # n_warmup_steps=7: never prune before epoch 7 (model still past warmup,
    # cosine decay has not yet differentiated configs much).
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,   # build baseline before pruning kicks in
        n_warmup_steps=7,     # don't prune before epoch 7
        interval_steps=1,     # check every epoch after that
    )

    study = optuna.create_study(
        study_name="bee_hparam_search",
        direction="maximize",
        pruner=pruner,
        storage=f"sqlite:///{db_path}",
        load_if_exists=args.load_existing,
    )

    # Enqueue the current best config as trial 0 — gives a concrete baseline
    # so the pruner has a meaningful median from the very start.
    if not args.load_existing and len(study.trials) == 0:
        study.enqueue_trial({
            "lr_backbone": 1e-4,
            "lr_head":     1e-3,
            "weight_decay": 1e-4,
            "aug_alpha":   0.4,
            "focal_gamma": 2.0,
        })
        print("Enqueued baseline trial (current best config) as trial 0.")

    # ── Run ───────────────────────────────────────────────────────────────────
    print(
        f"\nStarting study: {args.n_trials} trials × {args.epochs} epochs "
        f"(~{args.epochs} min each on Kaggle)\n"
        f"DB: {db_path}\n"
    )

    study.optimize(
        lambda trial: objective(trial, base_cfg, args.epochs),
        n_trials=args.n_trials,
        gc_after_trial=True,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    trials = study.trials
    n_pruned   = sum(t.state == optuna.trial.TrialState.PRUNED   for t in trials)
    n_complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in trials)

    print("\n" + "=" * 62)
    print(f"  Trials: {len(trials)}  |  complete: {n_complete}  |  pruned: {n_pruned}")
    print(f"  Best val_f1: {study.best_value:.4f}  (trial {study.best_trial.number})")
    print("  Best params:")
    for k, v in study.best_params.items():
        print(f"    {k:20s} = {v:.6g}")

    completed = sorted(
        [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE],
        key=lambda t: t.value,
        reverse=True,
    )
    print(f"\n  Top-{min(5, len(completed))} completed trials:")
    for t in completed[:5]:
        vals = "  ".join(f"{k}={v:.4g}" for k, v in t.params.items())
        print(f"    Trial {t.number:>3d}  val_f1={t.value:.4f}  {vals}")

    print(f"\n  DB stored at: {db_path}")
    print(f"  Visualise:  optuna-dashboard sqlite:///{db_path}")
    print("=" * 62)

    # Emit a ready-to-paste config override for the best params
    bp = study.best_params
    print("\n  ── Paste these into kaggle_train.ipynb (cell 3) ──")
    print(f'  cfg["optimizer"]["lr_backbone"]   = {bp["lr_backbone"]:.2e}')
    print(f'  cfg["optimizer"]["lr_head"]       = {bp["lr_head"]:.2e}')
    print(f'  cfg["optimizer"]["weight_decay"]  = {bp["weight_decay"]:.2e}')
    print(f'  cfg["augmentation"]["mixup_alpha"]  = {bp["aug_alpha"]:.3f}')
    print(f'  cfg["augmentation"]["cutmix_alpha"] = {bp["aug_alpha"]:.3f}')
    print(f'  cfg["loss"]["focal_gamma"]        = {bp["focal_gamma"]:.2f}')


if __name__ == "__main__":
    # Reduce verbosity: Optuna INFO logs clutter the per-epoch output.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    main()
