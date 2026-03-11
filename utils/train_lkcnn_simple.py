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


DEFAULT_CLASS_NAMES = [
    "Bursting",
    "Chaotic",
    "Oscillatory",
    "Quasiperiodic",
    "S2P",
    "S3P",
    "S4P",
    "SteadyState",
]


@dataclass
class TrainConfig:
    kernel_size: int = 28
    seed: int = 0
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    val_ratio: float = 0.2
    max_train_samples: int | None = None
    out_root: Path = Path("lkcnn_storage/custom")
    device: str | None = None


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_npz_list(npz_paths: list[Path]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not npz_paths:
        raise ValueError("No training npz files provided.")

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    class_names: list[str] | None = None

    for p in npz_paths:
        with np.load(p, allow_pickle=True) as d:
            x = d["x"].astype(np.float32)
            y = d["y"].astype(np.int64)
            x_list.append(x)
            y_list.append(y)
            if "class_names" in d:
                cn = [str(v) for v in d["class_names"].tolist()]
                if class_names is None:
                    class_names = cn
                elif class_names != cn:
                    raise RuntimeError(f"class_names mismatch in {p}")

    x_all = np.concatenate(x_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    if class_names is None:
        class_names = list(DEFAULT_CLASS_NAMES)
    return x_all, y_all, class_names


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


def train_lkcnn_from_npz(npz_paths: list[Path | str], cfg: TrainConfig) -> dict:
    npz_paths = [Path(p) for p in npz_paths]
    _set_seed(cfg.seed)

    x, y, class_names = _load_npz_list(npz_paths)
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

    model = Conv1DModel(cfg.kernel_size, x.shape[1], len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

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
        "kernel_size": int(cfg.kernel_size),
        "seed": int(cfg.seed),
        "epochs": int(cfg.epochs),
        "batch_size": int(cfg.batch_size),
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "val_ratio": float(cfg.val_ratio),
        "max_train_samples": None if cfg.max_train_samples is None else int(cfg.max_train_samples),
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "best_val_acc": float(best_val_acc),
        "npz_paths": [str(p) for p in npz_paths],
    }

    np.save(out_root / "train_losses.npy", np.array(train_losses, dtype=np.float32))
    np.save(out_root / "val_losses.npy", np.array(val_losses, dtype=np.float32))
    (out_root / "class_names.txt").write_text("\n".join(class_names), encoding="utf-8")
    (out_root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    result = {
        "best_model_path": str(best_model_path),
        "metrics_json": str(out_root / "metrics.json"),
        "train_losses_npy": str(out_root / "train_losses.npy"),
        "val_losses_npy": str(out_root / "val_losses.npy"),
        "class_names_txt": str(out_root / "class_names.txt"),
        "best_val_acc": float(best_val_acc),
    }
    return result
