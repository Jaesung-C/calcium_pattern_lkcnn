from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from machines.models import Conv1DModel
from utils.data_utils import TimeSeriesDataset

CLASS_NAMES = [
    "Bursting",
    "Chaotic",
    "Oscillatory",
    "Quasiperiodic",
    "S2P",
    "S3P",
    "S4P",
    "SteadyState",
]

DEFAULT_TRAIN_GROUPS: dict[str, list[str]] = {
    "Vinf": ["Vinf"],
    "V5678inf": ["Vinf", "V8", "V7", "V6", "V5"],
}


@dataclass
class DatasetTrainConfig:
    train_v: str
    seed: int
    kernel_size: int = 28
    phase: str = "Phase123"
    max_train_samples: int | None = 1000
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_ratio: float = 0.2
    out_root: Path | None = None
    device: str | None = None


def checkpoint_dir(
    train_v: str,
    phase: str,
    kernel_size: int,
    seed: int,
    max_train_samples: int | None,
) -> Path:
    max_tag = max_train_samples if max_train_samples is not None else "all"
    return Path(f"./lkcnn_storage/{train_v}/{phase}/kernel_{kernel_size}/seed_{seed}/max_samples_{max_tag}")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_xy_from_folder(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    x_path = folder / "x.npy"
    y_path = folder / "y.npy"
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Missing x.npy or y.npy in {folder}. Expected files: x.npy and y.npy"
        )
    x = np.load(x_path).astype(np.float32)
    y = np.load(y_path).astype(np.int64)

    if x.ndim != 2:
        raise ValueError(f"Expected 2D x array in {x_path}, got shape={x.shape}")
    if y.ndim != 1:
        raise ValueError(f"Expected 1D y array in {y_path}, got shape={y.shape}")
    if len(x) != len(y):
        raise ValueError(f"x/y length mismatch in {folder}: len(x)={len(x)} len(y)={len(y)}")
    return x, y


def _resolve_train_folders(
    dataset_root: Path,
    train_v: str,
    train_groups: dict[str, list[str]] | None,
) -> list[Path]:
    train_root = dataset_root / "train"
    if not train_root.exists():
        raise FileNotFoundError(f"Missing train root folder: {train_root}")

    direct = train_root / train_v
    if (direct / "x.npy").exists() and (direct / "y.npy").exists():
        return [direct]

    groups = dict(DEFAULT_TRAIN_GROUPS)
    if train_groups:
        groups.update(train_groups)

    if train_v not in groups:
        raise FileNotFoundError(
            f"No direct train folder for '{train_v}' and no train group mapping. "
            f"Checked: {direct}"
        )

    folders: list[Path] = []
    for v in groups[train_v]:
        f = train_root / v
        if not (f / "x.npy").exists() or not (f / "y.npy").exists():
            raise FileNotFoundError(
                f"Missing train files for grouped train_v='{train_v}', member='{v}'. "
                f"Expected: {f / 'x.npy'} and {f / 'y.npy'}"
            )
        folders.append(f)
    return folders


def _load_train_arrays(
    dataset_root: Path,
    train_v: str,
    train_groups: dict[str, list[str]] | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    folders = _resolve_train_folders(dataset_root, train_v, train_groups)

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for folder in folders:
        x, y = _load_xy_from_folder(folder)
        x_list.append(x)
        y_list.append(y)

    x_all = np.concatenate(x_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    return x_all, y_all, [str(p) for p in folders]


def _sample_cap(x: np.ndarray, y: np.ndarray, max_samples: int | None, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if max_samples is None or max_samples >= len(x):
        return x, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=max_samples, replace=False)
    return x[idx], y[idx]


def _evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            pred = torch.argmax(logits, dim=1)
            total_loss += float(loss.item()) * yb.size(0)
            total_correct += int((pred == yb).sum().item())
            total_count += int(yb.size(0))
    if total_count == 0:
        return 0.0, 0.0
    return total_loss / total_count, total_correct / total_count


def train_lkcnn_from_dataset(
    dataset_root: Path | str,
    cfg: DatasetTrainConfig,
    train_groups: dict[str, list[str]] | None = None,
) -> dict:
    dataset_root = Path(dataset_root)
    _set_seed(cfg.seed)

    x, y, source_folders = _load_train_arrays(dataset_root, cfg.train_v, train_groups)
    x, y = _sample_cap(x, y, cfg.max_train_samples, cfg.seed)

    try:
        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=cfg.val_ratio,
            random_state=cfg.seed,
            stratify=y,
        )
    except ValueError:
        print("[WARN] stratified split failed; falling back to random split without stratify.")
        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=cfg.val_ratio,
            random_state=cfg.seed,
            stratify=None,
        )

    x_train = x_train[:, None, :]
    x_val = x_val[:, None, :]
    ds_train = TimeSeriesDataset(x_train, y_train)
    ds_val = TimeSeriesDataset(x_val, y_val)
    dl_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=cfg.batch_size, shuffle=False)

    if cfg.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    model = Conv1DModel(cfg.kernel_size, x.shape[1], len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    if cfg.out_root is None:
        out_root = checkpoint_dir(
            train_v=cfg.train_v,
            phase=cfg.phase,
            kernel_size=cfg.kernel_size,
            seed=cfg.seed,
            max_train_samples=cfg.max_train_samples,
        )
    else:
        out_root = Path(cfg.out_root)

    out_root.mkdir(parents=True, exist_ok=True)
    best_model_path = out_root / "best_model.pt"

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_acc = -1.0

    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        running_count = 0

        for xb, yb in dl_train:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * yb.size(0)
            running_count += int(yb.size(0))

        train_loss = running_loss / max(running_count, 1)
        val_loss, val_acc = _evaluate(model, dl_val, criterion, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

        print(
            f"[Epoch {epoch + 1:03d}/{cfg.epochs:03d}] "
            f"train_loss={train_loss:.5f} val_loss={val_loss:.5f} val_acc={val_acc:.5f}"
        )

    metrics = {
        "train_v": str(cfg.train_v),
        "seed": int(cfg.seed),
        "kernel_size": int(cfg.kernel_size),
        "phase": str(cfg.phase),
        "epochs": int(cfg.epochs),
        "batch_size": int(cfg.batch_size),
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "val_ratio": float(cfg.val_ratio),
        "max_train_samples": None if cfg.max_train_samples is None else int(cfg.max_train_samples),
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "best_val_acc": float(best_val_acc),
        "dataset_root": str(dataset_root),
        "source_train_folders": source_folders,
    }

    np.save(out_root / "train_losses.npy", np.array(train_losses, dtype=np.float32))
    np.save(out_root / "val_losses.npy", np.array(val_losses, dtype=np.float32))
    (out_root / "class_names.txt").write_text("\n".join(CLASS_NAMES), encoding="utf-8")
    (out_root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return {
        "best_model_path": str(best_model_path),
        "metrics_json": str(out_root / "metrics.json"),
        "train_losses_npy": str(out_root / "train_losses.npy"),
        "val_losses_npy": str(out_root / "val_losses.npy"),
        "class_names_txt": str(out_root / "class_names.txt"),
        "best_val_acc": float(best_val_acc),
    }
