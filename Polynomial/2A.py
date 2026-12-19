import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from utils import(
    SEED,
    compute_classification_metrics,
    evaluate_and_report,
    load_dataset_splits,
    set_seed,
)

set_seed(SEED)
data = load_dataset_splits(standardize=False, seed=SEED)

X_train_raw, y_train = data["X_train"], data["y_train"]
X_val_raw, y_val = data["X_val"], data["y_val"]
X_test_raw, y_test = data["X_test"], data["y_test"]
num_classes = data["num_classes"]

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_raw)
X_val_poly = poly.transform(X_val_raw)
X_test_poly = poly.transform(X_test_raw)

scaler = StandardScaler()
X_train_poly = scaler.fit_transform(X_train_poly)
X_val_poly = scaler.transform(X_val_poly)
X_test_poly = scaler.transform(X_test_poly)

X_train_poly = torch.tensor(X_train_poly, dtype=torch.float32)
X_val_poly = torch.tensor(X_val_poly, dtype=torch.float32)
X_test_poly = torch.tensor(X_test_poly, dtype=torch.float32)
#sklearn 返回的是 NumPy 数组，没转回 PyTorch Tensor

num_features = X_train_poly.shape[1] 

train_loader = DataLoader(TensorDataset(X_train_poly, y_train), batch_size=64, shuffle=True)

model = nn.Linear(in_features=num_features, out_features=num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=1e-3)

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
        loss = criterion(train_logits, yb)
        loss.backward()
        optimizer.step()

        batch_size = yb.size(0)
        train_loss_sum += loss.item() * batch_size
        train_correct += (train_logits.argmax(dim=1) == yb).sum().item()
        train_total += batch_size

    train_loss = train_loss_sum / train_total
    train_acc = train_correct / train_total

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_poly)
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
    test_logits = model(X_test_poly)
    test_loss = criterion(test_logits, y_test).item()
    test_preds = test_logits.argmax(dim=1)
    test_probs = torch.softmax(test_logits, dim=1)

evaluate_and_report(
    y_test,
    test_preds,
    num_classes=num_classes,
    loss=test_loss,
    title="Polynomial Logistic Regression (2A) 最终盲测结果",
)
print(
    f"第 1 个测试样本的 {num_classes} 类预测概率: "
    f"{[round(p, 4) for p in test_probs[0].tolist()]} "
    f"-> 预测类别: {test_preds[0].item()} | 真实类别: {y_test[0].item()}"
)


import numpy as np

# 0. 确保加载的是 Val loss 最低的那个最佳模型（严禁看 Test 选特征）
# 如果你的 checkpoint 存的是字典（如 {"model_state_dict": ...}），改成 ckpt["model_state_dict"]
model.load_state_dict(best_state)
model.eval()

# 1. 拿到 77 维多项式特征名 & 形状为 [4, 77] 的权重矩阵
feature_names_77 = poly.get_feature_names_out(data["feature_names"])
W = model.weight.detach().cpu().numpy()  # 如果模型包了一层，可能是 model.linear.weight
assert W.shape[1] == len(feature_names_77), f"维度不匹配: W={W.shape}, names={len(feature_names_77)}"

# 2. 计算每个特征的重要性指标（跨 4 个类别聚合）
abs_W = np.abs(W)                  # shape: (4, 77)
score_max = abs_W.max(axis=0)      # shape: (77,) 某特征在 4 类中的最大绝对权重
score_mean = abs_W.mean(axis=0)    # shape: (77,) 某特征在 4 类中的平均绝对权重
dom_class = abs_W.argmax(axis=0)   # shape: (77,) 绝对权重最大的那个类别编号 (0~3)

# 3. 按 score_max 从大到小排序（想按平均权重排，把 score_max 换成 score_mean 即可）
order = np.argsort(score_max)[::-1]

print("\n=== Top-15 最重要特征 (按 max |W| 排序) ===")
print(f"{'Rank':<5} {'Feature':<38} {'max|W|':>8} {'mean|W|':>8} {'主导类别(带符号权重)'}")
print("-" * 82)
for rank, idx in enumerate(order[:15], start=1):
    c = dom_class[idx]
    print(f"{rank:<5} {feature_names_77[idx]:<38} {score_max[idx]:>8.4f} {score_mean[idx]:>8.4f}   class {c} ({W[c, idx]:+.4f})")

print("\n=== Bottom-10 最不重要特征 (按 max |W| 排序) ===")
print(f"{'Rank':<5} {'Feature':<38} {'max|W|':>8} {'mean|W|':>8} {'主导类别(带符号权重)'}")
print("-" * 82)
for rank, idx in enumerate(order[-10:], start=len(order) - 9):
    c = dom_class[idx]
    print(f"{rank:<5} {feature_names_77[idx]:<38} {score_max[idx]:>8.4f} {score_mean[idx]:>8.4f}   class {c} ({W[c, idx]:+.4f})")

import matplotlib.pyplot as plt

top_idx = order[:15][::-1]  # 反转一下，让第 1 名画在最上面
plt.figure(figsize=(9, 6))
plt.barh(feature_names_77[top_idx], score_max[top_idx])
plt.xlabel("max |W| across 4 classes")
plt.title("2A Model: Top-15 Feature Importance (Validation Best Checkpoint)")
plt.tight_layout()
plt.savefig("2A_top15_features.png", dpi=150)
plt.show()
