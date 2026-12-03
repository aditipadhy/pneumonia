"""Patient-wise FP32 and channel-reduced experiments for the revision.

The split is the frozen CSV generated for the review audit. Images are
preprocessed once with the project's grayscale/CLAHE/median/resize pipeline,
then trained in memory so the experiment is reproducible on a CPU.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_revision" / "reviewer_experiments"
CACHE = OUT / "preprocessed_patientwise.npz"


class FloatCNN(nn.Module):
    def __init__(self, channels: tuple[int, int, int, int]):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.BatchNorm2d(c1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.BatchNorm2d(c2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1), nn.BatchNorm2d(c3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c3, c4, 3, padding=1), nn.BatchNorm2d(c4), nn.ReLU(),
            nn.Dropout(0.4),
        )
        self.fc = nn.Linear(16 * 16 * c4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x).flatten(1))


def preprocess(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.createCLAHE(clipLimit=0.01, tileGridSize=(8, 8)).apply(img)
    img = cv2.medianBlur(img, 3)
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR)
    return img.astype(np.float32) / 255.0


def load_arrays(frame: pd.DataFrame):
    if CACHE.exists():
        cached = np.load(CACHE, allow_pickle=False)
        return cached["x"], cached["y"], cached["subset"]
    print(f"Precomputing {len(frame)} images with project preprocessing ...", flush=True)
    x = np.empty((len(frame), 1, 128, 128), dtype=np.float32)
    y = np.empty(len(frame), dtype=np.int64)
    subset = frame["Subset"].astype(str).to_numpy(dtype="U12")
    for i, row in enumerate(frame.itertuples(index=False)):
        x[i, 0] = preprocess(str(row.File))
        y[i] = 1 if str(row.Label) == "PNEUMONIA" else 0
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(frame)}", flush=True)
    np.savez_compressed(CACHE, x=x, y=y, subset=subset)
    return x, y, subset


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    n_pos = int(pos.sum()); n_neg = int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def outputs(model, loader):
    model.eval(); ys = []; scores = []
    with torch.no_grad():
        for x, y in loader:
            scores.extend(model(x).softmax(1)[:, 1].numpy().tolist())
            ys.extend(y.numpy().tolist())
    return np.asarray(ys), np.asarray(scores)


def choose_threshold(y, s):
    best = (-1e9, 0.5)
    for t in np.unique(np.r_[0.0, s, 1.0]):
        p = s >= t
        tpr = ((y == 1) & p).sum() / max(1, (y == 1).sum())
        fpr = ((y == 0) & p).sum() / max(1, (y == 0).sum())
        if tpr - fpr > best[0]: best = (float(tpr - fpr), float(t))
    return best[1]


def metric(y, s, threshold):
    p = s >= threshold
    tn = int(((y == 0) & ~p).sum()); fp = int(((y == 0) & p).sum())
    fn = int(((y == 1) & ~p).sum()); tp = int(((y == 1) & p).sum())
    sens = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp); f1 = 2 * prec * sens / max(1e-12, prec + sens)
    return {"Accuracy": (tp + tn) / len(y), "Sensitivity": sens, "Specificity": spec,
            "Precision": prec, "F1": f1, "AUC": auc_score(y, s), "TP": tp,
            "TN": tn, "FP": fp, "FN": fn, "DecisionThreshold": threshold}


def train_one(name, channels, x, y, subset, epochs, batch):
    masks = {s: subset == s for s in ("train", "validation", "test")}
    train_ds = TensorDataset(torch.from_numpy(x[masks["train"]]), torch.from_numpy(y[masks["train"]]))
    val_ds = TensorDataset(torch.from_numpy(x[masks["validation"]]), torch.from_numpy(y[masks["validation"]]))
    test_ds = TensorDataset(torch.from_numpy(x[masks["test"]]), torch.from_numpy(y[masks["test"]]))
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch)
    test_loader = DataLoader(test_ds, batch_size=batch)
    model = FloatCNN(tuple(channels))
    counts = np.bincount(y[masks["train"]], minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for epoch in range(epochs):
        model.train(); total = 0.0
        for xb, yb in train_loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step(); total += float(loss.item()) * len(yb)
        vy, vs = outputs(model, val_loader)
        vt = choose_threshold(vy, vs)
        vm = metric(vy, vs, vt)
        print(f"{name} epoch {epoch + 1}/{epochs}: loss={total/len(train_ds):.4f} val_acc={vm['Accuracy']:.4f}", flush=True)
    vy, vs = outputs(model, val_loader); threshold = choose_threshold(vy, vs)
    ty, ts = outputs(model, test_loader); metrics = metric(ty, ts, threshold)
    sample = torch.from_numpy(x[masks["test"]][0:1])
    for _ in range(5): model(sample)
    times = []
    for _ in range(20):
        t0 = time.perf_counter(); model(sample); times.append((time.perf_counter() - t0) * 1000)
    metrics["CPU_Inference_ms"] = float(np.median(times))
    metrics["Parameters"] = sum(p.numel() for p in model.parameters())
    metrics["ApproximateMACs"] = int(sum([(128*128*9*1*channels[0]), (64*64*9*channels[0]*channels[1]), (32*32*9*channels[1]*channels[2]), (16*16*9*channels[2]*channels[3]), (16*16*channels[3]*2)]))
    torch.save({"state_dict": model.state_dict(), "channels": channels, "metrics": metrics}, OUT / (name.lower().replace(" ", "_") + "_pytorch.pt"))
    return metrics


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--batch-size", type=int, default=128); args = ap.parse_args()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    frame = pd.read_csv(OUT / "patientwise_split.csv")
    x, y, subset = load_arrays(frame)
    results = []
    for name, channels in (("FP32 reference", [16, 32, 64, 128]), ("Channel-reduced", [8, 16, 32, 64])):
        m = train_one(name, channels, x, y, subset, args.epochs, args.batch_size)
        results.append({"Model": name, **m})
    fields = ["Model", "Accuracy", "Sensitivity", "Specificity", "Precision", "F1", "AUC", "TP", "TN", "FP", "FN", "DecisionThreshold", "CPU_Inference_ms", "Parameters", "ApproximateMACs"]
    with (OUT / "patientwise_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)
    print("PATIENTWISE_METRICS", results, flush=True)


if __name__ == "__main__":
    main()
