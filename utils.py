from pathlib import Path
import random
from typing import Optional

import numpy as np
import pandas as pd
import torch

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_split_indices(
    labels: torch.Tensor,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按类别分层划分训练 / 验证 / 测试集索引。

    使用独立的 torch.Generator(seed)，确保无论调用前后的随机状态如何，
    所有模型脚本拿到的 train_idx / val_idx / test_idx 完全一致。
    """
    if not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(labels, dtype=torch.int64)
    else:
        labels = labels.to(dtype=torch.int64)

    g = torch.Generator()
    g.manual_seed(seed)

    train_idx, val_idx, test_idx = [], [], []
    for cls in torch.unique(labels, sorted=True):
        cls_idx = torch.where(labels == cls)[0]
        cls_idx = cls_idx[torch.randperm(len(cls_idx), generator=g)]
        n_cls = len(cls_idx)
        n_train = int(n_cls * train_ratio)
        n_val = int(n_cls * val_ratio)
        train_idx.append(cls_idx[:n_train])
        val_idx.append(cls_idx[n_train : n_train + n_val])
        test_idx.append(cls_idx[n_train + n_val :])

    train_idx = torch.cat(train_idx)
    val_idx = torch.cat(val_idx)
    test_idx = torch.cat(test_idx)

    return (
        train_idx[torch.randperm(len(train_idx), generator=g)],
        val_idx[torch.randperm(len(val_idx), generator=g)],
        test_idx[torch.randperm(len(test_idx), generator=g)],
    )


def load_dataset_splits(
    csv_path: str | Path = "spindle_fault_diagnosis_clean.csv",
    label_col: str = "fault_label",
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    standardize: bool = True,
    seed: int = SEED,
) -> dict:
    """加载数据并按统一分层索引切分，返回 PyTorch Tensor 与 NumPy 数组。

    - standardize=True：仅用训练集统计量做 Z-score 标准化（适用于 LR / 多项式 / MLP）。
    - standardize=False：保留原始量纲（适用于决策树 / 随机森林等树模型）。
    """
    path = Path(csv_path)
    if not path.exists():
        candidate = Path(__file__).resolve().parent / csv_path
        if candidate.exists():
            path = candidate

    df = pd.read_csv(path)
    feature_names = [col for col in df.columns if col != label_col]

    X_np = df[feature_names].to_numpy(dtype="float32", copy=True)
    y_np = df[label_col].to_numpy(dtype="int64", copy=True)

    X = torch.from_numpy(X_np)
    y = torch.from_numpy(y_np)

    num_features = X.shape[1]
    num_classes = int(y.max().item()) + 1

    train_idx, val_idx, test_idx = stratified_split_indices(
        y, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )

    X_train, y_train = X[train_idx].clone(), y[train_idx].clone()
    X_val, y_val = X[val_idx].clone(), y[val_idx].clone()
    X_test, y_test = X[test_idx].clone(), y[test_idx].clone()

    mean, std = None, None
    if standardize:
        mean = X_train.mean(dim=0, keepdim=True)
        std = X_train.std(dim=0, keepdim=True).clamp_min(1e-8)
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std
        X_test = (X_test - mean) / std

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "X_train_np": X_train.numpy(),
        "y_train_np": y_train.numpy(),
        "X_val_np": X_val.numpy(),
        "y_val_np": y_val.numpy(),
        "X_test_np": X_test.numpy(),
        "y_test_np": y_test.numpy(),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "feature_names": feature_names,
        "num_features": num_features,
        "num_classes": num_classes,
        "mean": mean,
        "std": std,
    }


def _to_1d_int_numpy(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.int64).reshape(-1)
    return np.asarray(arr, dtype=np.int64).reshape(-1)


def compute_classification_metrics(
    y_true,
    y_pred,
    num_classes: Optional[int] = None,
) -> dict:
    """计算 Accuracy、Macro-F1、Weighted-F1、每类 Precision/Recall/F1 及混淆矩阵。"""
    yt = _to_1d_int_numpy(y_true)
    yp = _to_1d_int_numpy(y_pred)

    if num_classes is None:
        num_classes = int(max(yt.max(), yp.max())) + 1

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(
        tp, pred_count, out=np.zeros(num_classes, dtype=np.float64), where=pred_count > 0
    )
    recall = np.divide(
        tp, support, out=np.zeros(num_classes, dtype=np.float64), where=support > 0
    )
    denom = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        denom,
        out=np.zeros(num_classes, dtype=np.float64),
        where=denom > 0,
    )

    total = cm.sum()
    accuracy = float(tp.sum() / total) if total > 0 else 0.0
    macro_f1 = float(f1.mean())
    weighted_f1 = float(np.sum(f1 * support) / support.sum()) if support.sum() > 0 else 0.0

    per_class = []
    for c in range(num_classes):
        per_class.append(
            {
                "class": c,
                "support": int(support[c]),
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
            }
        )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def evaluate_and_report(
    y_true,
    y_pred,
    num_classes: Optional[int] = None,
    loss: Optional[float] = None,
    title: str = "最终盲测评估报告",
) -> dict:
    """统一打印完整多分类评估报告（Macro-F1、Weighted-F1、每类 P/R/F1、混淆矩阵）。"""
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=num_classes)
    cm = metrics["confusion_matrix"]
    n_cls = cm.shape[0]

    print(f"\n{'=' * 64}")
    print(f"[{title}]")
    loss_str = f"Loss: {loss:.4f} | " if loss is not None else ""
    print(
        f"{loss_str}"
        f"Accuracy: {metrics['accuracy'] * 100:.2f}% | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | "
        f"Weighted-F1: {metrics['weighted_f1']:.4f}"
    )

    print("\n各类别详细指标 (Per-Class Metrics):")
    print(f"{'Class':<8} {'Support':>8} {'Precision':>11} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 51)
    for row in metrics["per_class"]:
        print(
            f"Class {row['class']:<2} {row['support']:>8d} "
            f"{row['precision']:>11.4f} {row['recall']:>10.4f} {row['f1']:>10.4f}"
        )

    print(f"\n{n_cls}x{n_cls} 混淆矩阵 (行=真实类别 True, 列=预测类别 Pred):")
    header = f"{'True \\ Pred':<12}" + "".join(f"{f'Pred {c}':>9}" for c in range(n_cls))
    print(header)
    print("-" * len(header))
    for i in range(n_cls):
        row_vals = "".join(f"{cm[i, j]:>9d}" for j in range(n_cls))
        print(f"{f'True {i}':<12}{row_vals}")
    print("=" * 64)

    return metrics
