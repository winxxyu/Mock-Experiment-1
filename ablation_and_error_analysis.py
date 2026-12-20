import copy
import os

# 必须在导入 torch / sklearn / xgboost 之前设置，
# 避免 macOS 下 torch 与 xgboost 各自加载不同 libomp.dylib 触发段错误 (exit 139)。
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from Trees.GBDT import (
    build_2b_residual_features,
    fit_residual_baselines,
    tune_xgboost,
)
from Trees.RandomForest import tune_random_forest
from utils import (
    SEED,
    compute_classification_metrics,
    evaluate_and_report,
    load_dataset_splits,
    set_seed,
)


class MulticlassMLP(nn.Module):
    """与 Neural_network.py 完全一致的 3 层隐藏层多分类 MLP。"""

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
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_mlp(standardize: bool) -> dict:
    """复现 Neural_network.py 训练协议，对比是否做 Train-only Z-score 标准化。"""
    set_seed(SEED)
    data = load_dataset_splits(standardize=standardize, seed=SEED)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    num_features = data["num_features"]
    num_classes = data["num_classes"]

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)

    model = MulticlassMLP(in_features=num_features, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    best_val_loss = float("inf")
    best_epoch = 0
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

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test)
        test_loss = criterion(test_logits, y_test).item()
        test_preds = test_logits.argmax(dim=1).numpy()

    metrics = compute_classification_metrics(y_test, test_preds, num_classes=num_classes)
    return {
        "standardize": standardize,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "metrics": metrics,
        "preds": test_preds,
        "y_test": y_test.numpy(),
        "num_classes": num_classes,
    }


def run_poly_2a() -> np.ndarray:
    """复现 Polynomial/2A.py（77 维全量二阶多项式 + 逻辑回归）。"""
    set_seed(SEED)
    data = load_dataset_splits(standardize=False, seed=SEED)

    X_train_raw, y_train = data["X_train"], data["y_train"]
    X_val_raw, y_val = data["X_val"], data["y_val"]
    X_test_raw = data["X_test"]
    num_classes = data["num_classes"]

    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_raw)
    X_val_poly = poly.transform(X_val_raw)
    X_test_poly = poly.transform(X_test_raw)

    scaler = StandardScaler()
    X_train_poly = torch.tensor(scaler.fit_transform(X_train_poly), dtype=torch.float32)
    X_val_poly = torch.tensor(scaler.transform(X_val_poly), dtype=torch.float32)
    X_test_poly = torch.tensor(scaler.transform(X_test_poly), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_poly, y_train), batch_size=64, shuffle=True)

    model = nn.Linear(in_features=X_train_poly.shape[1], out_features=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=1e-3)

    best_val_loss = float("inf")
    best_state = None
    for _ in range(100):
        model.train()
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_poly), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(X_test_poly).argmax(dim=1).numpy()


def run_poly_2b() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """复现 Polynomial/2B.py（20 维物理残差精简特征 + 逻辑回归）。"""
    set_seed(SEED)
    data = load_dataset_splits(standardize=False, seed=SEED)

    raw_feature_names = data["feature_names"]
    num_classes = data["num_classes"]
    y_train, y_val = data["y_train"], data["y_val"]

    baselines = fit_residual_baselines(data["X_train_np"], raw_feature_names)
    X_train_feat, feat_names_2b = build_2b_residual_features(
        data["X_train_np"], raw_feature_names, baselines
    )
    X_val_feat, _ = build_2b_residual_features(
        data["X_val_np"], raw_feature_names, baselines
    )
    X_test_feat, _ = build_2b_residual_features(
        data["X_test_np"], raw_feature_names, baselines
    )
    test_lube_dev = X_test_feat[:, feat_names_2b.index("lube_p_dev")]
    test_axial_dev = X_test_feat[:, feat_names_2b.index("axial_dev")]

    scaler = StandardScaler()
    X_train_2b = torch.tensor(scaler.fit_transform(X_train_feat), dtype=torch.float32)
    X_val_2b = torch.tensor(scaler.transform(X_val_feat), dtype=torch.float32)
    X_test_2b = torch.tensor(scaler.transform(X_test_feat), dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_2b, y_train), batch_size=64, shuffle=True)

    model = nn.Linear(in_features=X_train_2b.shape[1], out_features=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)

    best_val_loss = float("inf")
    best_state = None
    for _ in range(100):
        model.train()
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_2b), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = model(X_test_2b).argmax(dim=1).numpy()
    return preds, test_lube_dev, test_axial_dev


def run_best_rf() -> tuple[np.ndarray, dict]:
    """复用 Trees/RandomForest.py 的验证集网格搜索选出最优 11 维随机森林。"""
    set_seed(SEED)
    data = load_dataset_splits(standardize=False, seed=SEED)
    ranked = tune_random_forest(
        data["X_train_np"],
        data["y_train_np"],
        data["X_val_np"],
        data["y_val_np"],
        n_estimators=300,
        num_classes=data["num_classes"],
    )
    best = ranked[0]
    preds = best["model"].predict(data["X_test_np"])
    return preds, best


def run_best_xgb_5a() -> tuple[np.ndarray, dict]:
    """复用 Trees/GBDT.py 的验证集网格搜索选出最优 11 维原始特征 XGBoost (5A)。"""
    set_seed(SEED)
    data = load_dataset_splits(standardize=False, seed=SEED)
    ranked = tune_xgboost(
        data["X_train_np"],
        data["y_train_np"],
        data["X_val_np"],
        data["y_val_np"],
        num_classes=data["num_classes"],
    )
    best = ranked[0]
    preds = best["model"].predict(data["X_test_np"])
    return preds, best


def run_best_xgb_5b() -> tuple[np.ndarray, dict]:
    """复用 Trees/GBDT.py 的验证集网格搜索选出最优 20 维物理残差 XGBoost (5B)。"""
    set_seed(SEED)
    data = load_dataset_splits(standardize=False, seed=SEED)
    raw_names = data["feature_names"]
    baselines = fit_residual_baselines(data["X_train_np"], raw_names)
    X_train_2b, _ = build_2b_residual_features(data["X_train_np"], raw_names, baselines)
    X_val_2b, _ = build_2b_residual_features(data["X_val_np"], raw_names, baselines)
    X_test_2b, _ = build_2b_residual_features(data["X_test_np"], raw_names, baselines)

    ranked = tune_xgboost(
        X_train_2b,
        data["y_train_np"],
        X_val_2b,
        data["y_val_np"],
        num_classes=data["num_classes"],
    )
    best = ranked[0]
    preds = best["model"].predict(X_test_2b)
    return preds, best


def main() -> None:
    # ==========================================================================
    # Part 1: MLP Z-score 标准化消融实验
    # ==========================================================================
    print("=" * 96)
    print("[Part 1] MLP Z-score 标准化消融实验 (standardize=True vs standardize=False)")
    print("=" * 96)

    res_std = run_mlp(standardize=True)
    res_raw = run_mlp(standardize=False)

    print(
        f"\n{'设置':<20} {'BestEp':>6} {'ValLoss':>9} {'TeLoss':>8} "
        f"{'TeAcc':>8} {'MacroF1':>8} {'W-F1':>8} "
        f"{'R(C0)':>7} {'R(C1)':>7} {'R(C2)':>7} {'R(C3)':>7}"
    )
    print("-" * 106)
    for label, res in [
        ("MLP (std=True)", res_std),
        ("MLP (std=False)", res_raw),
    ]:
        m = res["metrics"]
        recalls = [c["recall"] * 100 for c in m["per_class"]]
        print(
            f"{label:<20} {res['best_epoch']:>6d} {res['best_val_loss']:>9.4f} "
            f"{res['test_loss']:>8.4f} {m['accuracy']*100:>7.2f}% "
            f"{m['macro_f1']:>8.4f} {m['weighted_f1']:>8.4f} "
            f"{recalls[0]:>6.1f}% {recalls[1]:>6.1f}% {recalls[2]:>6.1f}% {recalls[3]:>6.1f}%"
        )

    evaluate_and_report(
        res_raw["y_test"],
        res_raw["preds"],
        num_classes=res_raw["num_classes"],
        loss=res_raw["test_loss"],
        title="消融实验：MLP 未标准化 (standardize=False) 测试集盲测报告",
    )

    # ==========================================================================
    # Part 2: 跨模型错误一致性与难样本诊断 (6 大非线性模型)
    #         MLP, Poly 2A, Poly 2B, RF (11D), XGBoost 5A (11D), XGBoost 5B (20D)
    # ==========================================================================
    print("\n" + "=" * 96)
    print("[Part 2] 跨模型错误一致性与共同错题集诊断 (6 大非线性模型)")
    print("=" * 96)

    raw_data = load_dataset_splits(standardize=False, seed=SEED)
    X_test_raw = raw_data["X_test_np"]
    y_test = raw_data["y_test_np"]
    test_idx = raw_data["test_idx"]
    feature_names = raw_data["feature_names"]
    num_classes = raw_data["num_classes"]
    col_idx = {name: i for i, name in enumerate(feature_names)}

    pred_mlp = res_std["preds"]
    pred_2a = run_poly_2a()
    pred_2b, test_lube_dev, test_axial_dev = run_poly_2b()
    pred_rf, rf_best = run_best_rf()
    pred_5a, xgb_5a_best = run_best_xgb_5a()
    pred_5b, xgb_5b_best = run_best_xgb_5b()

    print("\n[2.0 参与错误一致性分析的 6 组非线性模型复现核对 (Val 选型 -> Test 盲测)]")
    model_rows = [
        ("MLP (std=True)", "ep=18, 11D", pred_mlp),
        ("Poly 2A", "77D deg-2", pred_2a),
        ("Poly 2B", "20D residual", pred_2b),
        (
            "RF (11D)",
            f"d={rf_best['max_depth']}, leaf={rf_best['min_samples_leaf']}, mf={rf_best['max_features']}",
            pred_rf,
        ),
        (
            "XGBoost 5A (11D)",
            f"d={xgb_5a_best['max_depth']}, lr={xgb_5a_best['learning_rate']}, "
            f"mcw={xgb_5a_best['min_child_weight']}, l2={xgb_5a_best['reg_lambda']}, "
            f"trees={xgb_5a_best['best_iteration'] + 1}",
            pred_5a,
        ),
        (
            "XGBoost 5B (20D)",
            f"d={xgb_5b_best['max_depth']}, lr={xgb_5b_best['learning_rate']}, "
            f"mcw={xgb_5b_best['min_child_weight']}, l2={xgb_5b_best['reg_lambda']}, "
            f"trees={xgb_5b_best['best_iteration'] + 1}",
            pred_5b,
        ),
    ]
    print(f"{'模型':<18} {'Val 选型配置':<38} {'TestAcc':>8} {'MacroF1':>9}")
    print("-" * 77)
    for name, cfg_str, preds in model_rows:
        m = compute_classification_metrics(y_test, preds, num_classes=num_classes)
        print(f"{name:<18} {cfg_str:<38} {m['accuracy']*100:>7.2f}% {m['macro_f1']:>9.4f}")

    wrong_counts_6 = (
        (pred_mlp != y_test).astype(int)
        + (pred_2a != y_test).astype(int)
        + (pred_2b != y_test).astype(int)
        + (pred_rf != y_test).astype(int)
        + (pred_5a != y_test).astype(int)
        + (pred_5b != y_test).astype(int)
    )

    print("\n[2.1 200 条测试样本的错误一致性分布 (6 大非线性模型)]")
    for k in range(7):
        cnt = int((wrong_counts_6 == k).sum())
        print(f"  {k}/6 个模型判错: {cnt:3d} 条 ({cnt / len(y_test) * 100:5.1f}%)")

    hard_cols = [
        "spindle_rpm",
        "load_torque_nm",
        "vibration_rms_g",
        "hf_kurtosis",
        "bearing_temp_c",
        "lube_pressure_kpa",
        "oil_debris_ppm",
        "axial_shift_mm",
    ]

    print("\n[2.2 被 >= 3/6 个模型共同判错的测试样本明细 (6/6 全错优先)]")
    header = (
        f"{'CSVRow':>6} {'Wrong':>5} {'True':>4} {'MLP/2A/2B/RF/5A/5B':>18} "
        f"{'RPM':>7} {'Torque':>7} {'Vib':>6} {'Kurt':>6} {'Temp':>6} "
        f"{'LubeP':>6} {'Debris':>7} {'Axial':>9} {'LubeDev':>8} {'AxDev':>9}"
    )
    print(header)
    print("-" * len(header))

    hard_indices = sorted(
        np.where(wrong_counts_6 >= 3)[0].tolist(),
        key=lambda i: (-int(wrong_counts_6[i]), int(test_idx[i].item())),
    )
    for i in hard_indices:
        csv_row = int(test_idx[i].item())
        preds_str = (
            f"{pred_mlp[i]}/{pred_2a[i]}/{pred_2b[i]}/"
            f"{pred_rf[i]}/{pred_5a[i]}/{pred_5b[i]}"
        )
        vals = {n: float(X_test_raw[i, col_idx[n]]) for n in hard_cols}
        print(
            f"{csv_row:06d} {wrong_counts_6[i]:>3d}/6 {int(y_test[i]):>4d} {preds_str:>18} "
            f"{vals['spindle_rpm']:>7.0f} {vals['load_torque_nm']:>7.2f} "
            f"{vals['vibration_rms_g']:>6.3f} {vals['hf_kurtosis']:>6.3f} "
            f"{vals['bearing_temp_c']:>6.2f} {vals['lube_pressure_kpa']:>6.1f} "
            f"{vals['oil_debris_ppm']:>7.2f} {vals['axial_shift_mm']:>+9.5f} "
            f"{test_lube_dev[i]:>+8.1f} {test_axial_dev[i]:>+9.5f}"
        )


if __name__ == "__main__":
    main()
