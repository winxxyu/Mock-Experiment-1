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

# 2. 定义模型与优化器（加 momentum=0.9 并增加轮数，确保线性基线充分收敛）
model = nn.Linear(in_features=num_features, out_features=num_classes)

weight_decay = 1e-4
num_epochs = 200
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.02, momentum=0.9, weight_decay=weight_decay
)

best_val_loss = float("inf")
best_epoch = 0
best_state = None
train_loss_history: list[float] = []

for epoch in range(num_epochs):
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    for Xb, yb in train_loader:
        optimizer.zero_grad()
        logits = model(Xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        batch_size = yb.size(0)
        train_loss_sum += loss.item() * batch_size
        train_correct += (logits.argmax(dim=1) == yb).sum().item()
        train_total += batch_size

    train_loss = train_loss_sum / train_total
    train_acc = train_correct / train_total
    train_loss_history.append(train_loss)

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
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())

    if (epoch + 1) % 20 == 0:
        print(
            f"Epoch {epoch+1:03d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']*100:.1f}% | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

# 3. 收敛性核查：检查最优轮次与最后 10 轮 Train Loss 变化幅度
if len(train_loss_history) >= 11:
    loss_delta = abs(train_loss_history[-1] - train_loss_history[-11])
    print(
        f"\n[收敛性核查] Best Val Epoch: {best_epoch:03d}/{num_epochs} "
        f"(Best Val Loss: {best_val_loss:.4f}) | "
        f"最后 10 轮 Train Loss 变化量: {loss_delta:.6f}"
    )

# 4. 恢复验证集最优权重并输出测试集完整报告
if best_state is not None:
    model.load_state_dict(best_state)

model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    test_loss = criterion(test_logits, y_test).item()
    test_preds = test_logits.argmax(dim=1)

evaluate_and_report(
    y_test,
    test_preds,
    num_classes=num_classes,
    loss=test_loss,
    title="PyTorch Logistic Regression 最终盲测结果",
)

# 5. 用精确凸优化解做交叉验证（优先 sklearn L-BFGS，若未安装则退回 PyTorch L-BFGS）
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    # 对齐正则强度：PyTorch 平均损失上的 weight_decay 对应 sklearn 的 C = 1 / (N * weight_decay)
    c_equiv = 1.0 / (len(X_train) * weight_decay)
    sk_lr = LogisticRegression(C=c_equiv, max_iter=1000, random_state=SEED)
    sk_lr.fit(data["X_train_np"], data["y_train_np"])

    sk_val_loss = float(log_loss(data["y_val_np"], sk_lr.predict_proba(data["X_val_np"])))
    sk_test_loss = float(log_loss(data["y_test_np"], sk_lr.predict_proba(data["X_test_np"])))
    sk_test_preds = sk_lr.predict(data["X_test_np"])

    print(
        f"\n[精确解交叉验证] sklearn L-BFGS Val Loss: {sk_val_loss:.4f} "
        f"(vs PyTorch Best Val Loss: {best_val_loss:.4f})"
    )
    evaluate_and_report(
        data["y_test_np"],
        sk_test_preds,
        num_classes=num_classes,
        loss=sk_test_loss,
        title="sklearn LogisticRegression (L-BFGS 精确解) 交叉验证",
    )
except ImportError:
    lbfgs_model = nn.Linear(in_features=num_features, out_features=num_classes)
    lbfgs_opt = torch.optim.LBFGS(
        lbfgs_model.parameters(), lr=1.0, max_iter=200, line_search_fn="strong_wolfe"
    )

    def closure():
        lbfgs_opt.zero_grad()
        logits = lbfgs_model(X_train)
        l2 = 0.5 * weight_decay * sum((p**2).sum() for p in lbfgs_model.parameters())
        total_loss = criterion(logits, y_train) + l2
        total_loss.backward()
        return total_loss

    lbfgs_opt.step(closure)
    lbfgs_model.eval()
    with torch.no_grad():
        lbfgs_val_loss = criterion(lbfgs_model(X_val), y_val).item()
        lbfgs_test_logits = lbfgs_model(X_test)
        lbfgs_test_loss = criterion(lbfgs_test_logits, y_test).item()
        lbfgs_test_preds = lbfgs_test_logits.argmax(dim=1)

    print(
        f"\n[精确解交叉验证] PyTorch L-BFGS Val Loss: {lbfgs_val_loss:.4f} "
        f"(vs SGD+Momentum Best Val Loss: {best_val_loss:.4f})"
    )
    evaluate_and_report(
        y_test,
        lbfgs_test_preds,
        num_classes=num_classes,
        loss=lbfgs_test_loss,
        title="PyTorch L-BFGS 精确凸优化解 交叉验证",
    )
