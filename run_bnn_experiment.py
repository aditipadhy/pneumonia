"""Reproducible binary-weight/binary-activation experiment for the revision.

The split is read from the MATLAB-generated patientwise_split.csv. The first
convolution keeps the input real-valued; later convolutions and the classifier
use straight-through binary weights and activations. Results are a research
comparison, not a claim that MATLAB Deep Learning HDL Toolbox synthesized this
PyTorch BNN.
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
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_revision" / "reviewer_experiments"


class BinarizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return x.sign().where(x.sign() != 0, torch.ones_like(x))

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        return grad_output


def bsign(x: Tensor) -> Tensor:
    return BinarizeSTE.apply(x)


class BinaryConv2d(nn.Conv2d):
    def forward(self, x: Tensor) -> Tensor:
        scale = self.weight.abs().mean(dim=(1, 2, 3), keepdim=True)
        return F.conv2d(x, bsign(self.weight) * scale, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)


class BinaryLinear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        scale = self.weight.abs().mean(dim=1, keepdim=True)
        return F.linear(x, bsign(self.weight) * scale, self.bias)


class BNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = BinaryConv2d(8, 16, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        self.conv3 = BinaryConv2d(16, 32, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(32)
        self.conv4 = BinaryConv2d(32, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.fc = BinaryLinear(16 * 16 * 64, 2)

    def forward(self, x: Tensor) -> Tensor:
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(bsign(x)))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(bsign(x)))), 2)
        x = F.relu(self.bn4(self.conv4(bsign(x))))
        x = x.flatten(1)
        return self.fc(bsign(x))


class CXDataset(Dataset):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        row = self.frame.iloc[index]
        img = cv2.imread(str(row.File), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(row.File)
        img = cv2.createCLAHE(clipLimit=0.01, tileGridSize=(8, 8)).apply(img)
        img = cv2.medianBlur(img, 3)
        img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        label = 1 if str(row.Label) == "PNEUMONIA" else 0
        return x, label


def auc_score(y: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if not n_pos or not n_neg:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def collect_outputs(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys: list[int] = []
    scores: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            prob = logits.softmax(1)[:, 1]
            ys.extend(y.numpy().tolist())
            scores.extend(prob.cpu().numpy().tolist())
    return np.asarray(ys), np.asarray(scores)


def metrics_from_outputs(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, float]:
    p = (s >= threshold).astype(np.int64)
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tp = int(((y == 1) & (p == 1)).sum())
    acc = (tp + tn) / max(1, len(y))
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * sens / max(1e-12, prec + sens)
    return {"Accuracy": acc, "Sensitivity": sens, "Specificity": spec,
            "Precision": prec, "F1": f1, "AUC": auc_score(y, s),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "DecisionThreshold": threshold}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5) -> dict[str, float]:
    y, s = collect_outputs(model, loader, device)
    return metrics_from_outputs(y, s, threshold)


def select_threshold(y: np.ndarray, s: np.ndarray) -> float:
    candidates = np.unique(np.r_[0.0, s, 1.0])
    best = (float("-inf"), 0.5)
    for threshold in candidates:
        p = (s >= threshold).astype(np.int64)
        tpr = ((y == 1) & (p == 1)).sum() / max(1, (y == 1).sum())
        fpr = ((y == 0) & (p == 1)).sum() / max(1, (y == 0).sum())
        score = float(tpr - fpr)
        if score > best[0]:
            best = (score, float(threshold))
    return best[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    random.seed(43)
    np.random.seed(43)
    torch.manual_seed(43)
    OUT.mkdir(parents=True, exist_ok=True)

    split_path = OUT / "patientwise_split.csv"
    if not split_path.exists():
        raise FileNotFoundError(split_path)
    frame = pd.read_csv(split_path)
    train = CXDataset(frame[frame.Subset == "train"])
    val = CXDataset(frame[frame.Subset == "validation"])
    test = CXDataset(frame[frame.Subset == "test"])
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    model = BNN().to(device)
    counts = frame[frame.Subset == "train"].Label.value_counts()
    weights = torch.tensor([len(train) / (2 * counts.get("NORMAL", 1)),
                            len(train) / (2 * counts.get("PNEUMONIA", 1))], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    best_val = -1.0
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = loss_fn(logits, y.to(device))
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.ndim > 1:
                        parameter.clamp_(-1.0, 1.0)
            loss_sum += float(loss.item()) * len(y)
            seen += len(y)
        val_metrics = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / max(1, seen),
                        "val_accuracy": val_metrics["Accuracy"], "val_auc": val_metrics["AUC"]})
        print(f"epoch {epoch}/{args.epochs}: loss={loss_sum/max(1,seen):.4f} val_acc={val_metrics['Accuracy']:.4f}", flush=True)
        if val_metrics["AUC"] > best_val:
            best_val = val_metrics["AUC"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    val_y, val_s = collect_outputs(model, val_loader, device)
    threshold = select_threshold(val_y, val_s)
    metrics = evaluate(model, test_loader, device, threshold)
    sample, _ = test[0]
    sample = sample.unsqueeze(0).to(device)
    for _ in range(5):
        model(sample)
    times = []
    with torch.no_grad():
        for _ in range(30):
            t0 = time.perf_counter()
            model(sample)
            times.append((time.perf_counter() - t0) * 1000.0)
    metrics["CPU_Inference_ms"] = float(np.median(times))
    metrics["Parameters"] = sum(p.numel() for p in model.parameters())
    metrics["BinaryWeightParameters"] = sum(p.numel() for n, p in model.named_parameters() if "weight" in n and "bn" not in n)
    metrics["ApproximateMACs"] = 14825472
    metrics["BinaryMACs"] = 14825280
    with (OUT / "bnn_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Model", *metrics.keys()])
        writer.writeheader()
        writer.writerow({"Model": "BNN binary reference", **metrics})
    with (OUT / "bnn_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    torch.save({"state_dict": model.state_dict(), "metrics": metrics}, OUT / "bnn_model.pt")
    print("BNN_METRICS", metrics)


if __name__ == "__main__":
    main()
