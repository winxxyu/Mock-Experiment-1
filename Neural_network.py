import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils import (
    SEED,
    compute_classification_metrics,
    evaluate_and_report,
    load_dataset_splits,
    set_seed,
)

# 1. 固定随机种子并加载统一分层划分的数据集
set_seed(SEED)
data = load_dataset_splits(standardize=True, seed=SEED)

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]
num_features = data["num_features"]
num_classes = data["num_classes"]

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)

class MulticlassMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(p=0.12),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.1),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
model = MulticlassMLP(in_features=num_features, num_classes=num_classes)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

best_val_loss = float("inf")
best_state = None

for epoch in range(100):
    model.train()
    for Xb, yb in train_loader:
        optimizer.zero_grad()
        logits = model(Xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_loss = criterion(val_logits, y_val).item()
        val_preds = val_logits.argmax(dim=1)
        val_metrics = compute_classification_metrics(
            y_val, val_preds, num_classes=num_classes
        )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch+1:02d} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']*100:.1f}% | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    test_loss = criterion(test_logits, y_test).item()
    test_preds = test_logits.argmax(dim=1)
    test_probs = torch.softmax(test_logits, dim=1)

evaluate_and_report(
    y_test,
    test_preds,
    num_classes=num_classes,
    loss=test_loss,
    title="多分类 MLP 最终盲测结果",
)
print(
    f"第 1 个测试样本的 {num_classes} 类预测概率: "
    f"{[round(p, 4) for p in test_probs[0].tolist()]} "
    f"-> 预测类别: {test_preds[0].item()} | 真实类别: {y_test[0].item()}"
)