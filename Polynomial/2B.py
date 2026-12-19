import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from utils import (
    SEED,
    compute_classification_metrics,
    evaluate_and_report,
    load_dataset_splits,
    set_seed,
)

# ==============================================================================
# 1. 固定随机种子 & 加载原始数据（保持与 2A 完全一致的 Train / Val / Test 划分）
# ==============================================================================
set_seed(SEED)
data = load_dataset_splits(standardize=False, seed=SEED)

X_train_np = data["X_train_np"]
X_val_np = data["X_val_np"]
X_test_np = data["X_test_np"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

raw_feature_names = data["feature_names"]
num_classes = data["num_classes"]


# ==============================================================================
# 2. 构造 2B 精简物理特征（支持 "basic" 入门版 / "residual" 高阶残差版）
# ==============================================================================
FEATURE_MODE = "residual"  # 可切换为 "residual" 对比高阶残差版


def fit_residual_baselines(X_train: np.ndarray, feature_names: list[str]) -> dict:
    """仅在训练集上拟合正常物理基准线，严禁接触 Val / Test（防止数据泄漏）。"""
    col = {name: X_train[:, i] for i, name in enumerate(feature_names)}
    power_proxy = col["spindle_rpm"] * col["load_torque_nm"]

    # 中图：用 [rpm, torque, power_proxy] 拟合正常油压中线 P_mid
    X_lube = np.column_stack([col["spindle_rpm"], col["load_torque_nm"], power_proxy])
    reg_lube = LinearRegression().fit(X_lube, col["lube_pressure_kpa"])

    # 左图：用 bearing_temp_c 拟合轴向热膨胀中线
    X_axial = col["bearing_temp_c"][:, None]
    reg_axial = LinearRegression().fit(X_axial, col["axial_shift_mm"])

    return {"reg_lube": reg_lube, "reg_axial": reg_axial}


def build_2b_features(
    X_raw: np.ndarray,
    feature_names: list[str],
    mode: str = "basic",
    baselines: dict | None = None,
) -> tuple[np.ndarray, list[str]]:
    """从原始传感器数据构造 2B 精简特征矩阵及特征名列表。"""
    col = {name: X_raw[:, i] for i, name in enumerate(feature_names)}

    # 基础 10 列：剔除无用的环境湿度 ambient_humidity_pct
    base_names = [n for n in feature_names if n != "ambient_humidity_pct"]
    cols = [col[n] for n in base_names]
    names = list(base_names)

    power_proxy = col["spindle_rpm"] * col["load_torque_nm"]

    if mode == "basic":
        # 方案 A：入门好写版（10 原始 + 9 衍生 = 19 维）
        extra = {
            # Class 2：双向轴向位移 + 离心振动
            "axial_shift_sq": col["axial_shift_mm"] ** 2,
            "rpm_sq": col["spindle_rpm"] ** 2,
            "rpm_x_vib": col["spindle_rpm"] * col["vibration_rms_g"],
            # Class 3：油压-功率双翼斜带
            "power_proxy": power_proxy,
            "lube_p_sq": col["lube_pressure_kpa"] ** 2,
            "lube_p_x_power": col["lube_pressure_kpa"] * power_proxy,
            # Class 1：峭度-磨粒 L 型双分支
            "kurt_sq": col["hf_kurtosis"] ** 2,
            "debris_log": np.log1p(np.clip(col["oil_debris_ppm"], 0.0, None)),
            "kurt_x_debris": col["hf_kurtosis"] * col["oil_debris_ppm"],
        }
    elif mode == "residual":
        # 方案 B：高阶残差版（10 原始 + 10 衍生 = 20 维）
        if baselines is None:
            raise ValueError("mode='residual' 时必须传入训练集拟合的 baselines")

        X_lube = np.column_stack([col["spindle_rpm"], col["load_torque_nm"], power_proxy])
        lube_p_mid = baselines["reg_lube"].predict(X_lube)
        lube_p_dev = col["lube_pressure_kpa"] - lube_p_mid

        axial_mid = baselines["reg_axial"].predict(col["bearing_temp_c"][:, None])
        axial_dev = col["axial_shift_mm"] - axial_mid

        extra = {
            # Class 2：扣掉热膨胀后的双向位移残差 + 离心振动
            "axial_dev": axial_dev,
            "axial_dev_sq": axial_dev ** 2,
            "rpm_sq": col["spindle_rpm"] ** 2,
            "rpm_x_vib": col["spindle_rpm"] * col["vibration_rms_g"],
            # Class 3：扣掉工况基准后的油压偏离残差
            "power_proxy": power_proxy,
            "lube_p_dev": lube_p_dev,
            "lube_p_dev_sq": lube_p_dev ** 2,
            # Class 1：峭度-磨粒 L 型双分支
            "kurt_sq": col["hf_kurtosis"] ** 2,
            "debris_log": np.log1p(np.clip(col["oil_debris_ppm"], 0.0, None)),
            "kurt_x_debris": col["hf_kurtosis"] * col["oil_debris_ppm"],
        }
    else:
        raise ValueError(f"不支持的 FEATURE_MODE: {mode}，请使用 'basic' 或 'residual'")

    for feat_name, feat_values in extra.items():
        cols.append(feat_values)
        names.append(feat_name)

    return np.column_stack(cols).astype(np.float32), names


baselines = (
    fit_residual_baselines(X_train_np, raw_feature_names)
    if FEATURE_MODE == "residual"
    else None
)

X_train_feat, feature_names_2b = build_2b_features(
    X_train_np, raw_feature_names, mode=FEATURE_MODE, baselines=baselines
)
X_val_feat, _ = build_2b_features(
    X_val_np, raw_feature_names, mode=FEATURE_MODE, baselines=baselines
)
X_test_feat, _ = build_2b_features(
    X_test_np, raw_feature_names, mode=FEATURE_MODE, baselines=baselines
)


# ==============================================================================
# 3. Train-only Z-score 标准化 & 转换为 PyTorch Tensor / DataLoader
# ==============================================================================
scaler = StandardScaler()
X_train_2b = torch.tensor(scaler.fit_transform(X_train_feat), dtype=torch.float32)
X_val_2b = torch.tensor(scaler.transform(X_val_feat), dtype=torch.float32)
X_test_2b = torch.tensor(scaler.transform(X_test_feat), dtype=torch.float32)

num_features = X_train_2b.shape[1]
train_loader = DataLoader(
    TensorDataset(X_train_2b, y_train),
    batch_size=64,
    shuffle=True,
)

print(f"[2B 数据准备完成] mode={FEATURE_MODE} | 特征维度={num_features} | 类别数={num_classes}")
print(f"Train: {tuple(X_train_2b.shape)} | Val: {tuple(X_val_2b.shape)} | Test: {tuple(X_test_2b.shape)}")
print("特征列表:", feature_names_2b)


# ==============================================================================
# 4. 构建模型、训练循环与评估
#    可用变量: X_train_2b, y_train, X_val_2b, y_val, X_test_2b, y_test,
#              train_loader, num_features, num_classes, feature_names_2b
# ==============================================================================

model = nn.Linear(in_features=num_features, out_features=num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)

num_epochs = 100
best_val_loss = float("inf")
best_epoch = 0
best_state = None

for epoch in range(num_epochs):
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    for Xb, yb in train_loader:
        optimizer.zero_grad()
        train_logits = model(Xb)
        train_loss = criterion(train_logits, yb)
        train_loss.backward()
        optimizer.step()

        batch_size = yb.size(0)
        train_loss_sum += train_loss.item() * batch_size
        train_correct += (train_logits.argmax(dim=1) == yb).sum().item()
        train_total += batch_size

    train_loss = train_loss_sum / train_total
    train_acc = train_correct / train_total

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_2b)
        val_loss = criterion(val_logits, y_val).item()
        val_preds = val_logits.argmax(dim=1)
        val_metrics = compute_classification_metrics(y_val, val_preds, num_classes=num_classes)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch+1:03d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']*100:.1f}% | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )
print(f"\n[训练汇总] Best Val Epoch: {best_epoch:03d}/{num_epochs} | Best Val Loss: {best_val_loss:.4f}")

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_logits = model(X_test_2b)
    test_loss = criterion(test_logits, y_test).item()
    test_preds = test_logits.argmax(dim=1)
    test_probs = torch.softmax(test_logits, dim=1)

evaluate_and_report(
    y_test,
    test_preds,
    num_classes=num_classes,
    loss=test_loss,
    title="Polynomial Logistic Regression (2B) 最终盲测结果",
)
print(
    f"第 1 个测试样本的 {num_classes} 类预测概率: "
    f"{[round(p, 4) for p in test_probs[0].tolist()]} "
    f"-> 预测类别: {test_preds[0].item()} | 真实类别: {y_test[0].item()}"
)