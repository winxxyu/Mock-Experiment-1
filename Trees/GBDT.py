import os
import sys
from pathlib import Path

# 必须在导入 sklearn / xgboost / torch(utils) 之前设置，
# 避免 macOS 下 torch 与 xgboost 各自加载不同 libomp.dylib 触发段错误 (exit 139)。
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

from utils import (
    SEED,
    compute_classification_metrics,
    evaluate_and_report,
    load_dataset_splits,
    set_seed,
)


# ==============================================================================
# 验证集网格搜索（严格仅使用 Val Set 选型与早停，严禁触碰 Test Set）
# 方法论提醒：48 组超参同时使用同一份 200 条 Val Set 做早停与 Top-1 选型，
# 虽未泄漏 Test Set，但在小验证集上理论上可能出现轻微“验证集过拟合”，
# 因此结果分析时应同时对照 Val F1 与 Test F1（更严谨的后续做法是嵌套 CV / K-Fold）。
# ==============================================================================
def tune_xgboost(
    X_tr,
    y_tr,
    X_va,
    y_va,
    n_estimators: int = 1500,
    early_stopping_rounds: int = 40,
    num_classes: int | None = None,
) -> list[dict]:
    if num_classes is None:
        num_classes = int(max(np.max(y_tr), np.max(y_va))) + 1

    max_depth_grid = [3, 4, 6, 8]
    learning_rate_grid = [0.03, 0.05, 0.1]
    min_child_weight_grid = [1, 3]
    reg_lambda_grid = [1.0, 5.0]

    results: list[dict] = []
    for max_depth in max_depth_grid:
        for lr in learning_rate_grid:
            for min_child_weight in min_child_weight_grid:
                for reg_lambda in reg_lambda_grid:
                    clf = XGBClassifier(
                        n_estimators=n_estimators,
                        learning_rate=lr,
                        max_depth=max_depth,
                        min_child_weight=min_child_weight,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=reg_lambda,
                        eval_metric="mlogloss",
                        early_stopping_rounds=early_stopping_rounds,
                        random_state=SEED,
                        n_jobs=1,
                    )
                    clf.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        verbose=False,
                    )

                    tr_m = compute_classification_metrics(
                        y_tr, clf.predict(X_tr), num_classes=num_classes
                    )
                    va_preds = clf.predict(X_va)
                    va_probs = clf.predict_proba(X_va)
                    va_m = compute_classification_metrics(
                        y_va, va_preds, num_classes=num_classes
                    )
                    va_loss = float(log_loss(y_va, va_probs))

                    results.append(
                        {
                            "max_depth": max_depth,
                            "learning_rate": lr,
                            "min_child_weight": min_child_weight,
                            "reg_lambda": reg_lambda,
                            "best_iteration": int(clf.best_iteration),
                            "train_acc": tr_m["accuracy"],
                            "train_macro_f1": tr_m["macro_f1"],
                            "val_acc": va_m["accuracy"],
                            "val_macro_f1": va_m["macro_f1"],
                            "val_logloss": va_loss,
                            "model": clf,
                        }
                    )

    # 主指标：Val Macro-F1；次级：Val Acc、更低 Val LogLoss、更浅树深、更强正则
    results.sort(
        key=lambda r: (
            r["val_macro_f1"],
            r["val_acc"],
            -r["val_logloss"],
            -r["max_depth"],
            r["reg_lambda"],
        ),
        reverse=True,
    )
    return results


# ==============================================================================
# 2B 物理残差特征构造（Train-only 拟合基准线）
# 本地复用 2B 残差特征公式（避免导入 Polynomial/2B.py 触发其顶层训练）
# ==============================================================================
def fit_residual_baselines(X_tr: np.ndarray, feat_names: list[str]) -> dict:
    """仅在全量训练集 X_train 上拟合全局线性基线（含故障样本，严禁接触 Val / Test 防止泄漏）。"""
    col = {name: X_tr[:, i] for i, name in enumerate(feat_names)}
    power_proxy = col["spindle_rpm"] * col["load_torque_nm"]

    X_lube = np.column_stack([col["spindle_rpm"], col["load_torque_nm"], power_proxy])
    reg_lube = LinearRegression().fit(X_lube, col["lube_pressure_kpa"])

    X_axial = col["bearing_temp_c"][:, None]
    reg_axial = LinearRegression().fit(X_axial, col["axial_shift_mm"])
    return {"reg_lube": reg_lube, "reg_axial": reg_axial}


def build_2b_residual_features(
    X_raw: np.ndarray,
    feat_names: list[str],
    baselines: dict,
) -> tuple[np.ndarray, list[str]]:
    """构造与 Polynomial/2B.py (mode='residual') 完全一致的 20 维物理残差特征。"""
    col = {name: X_raw[:, i] for i, name in enumerate(feat_names)}

    base_names = [n for n in feat_names if n != "ambient_humidity_pct"]
    cols = [col[n] for n in base_names]
    out_names = list(base_names)

    power_proxy = col["spindle_rpm"] * col["load_torque_nm"]
    X_lube = np.column_stack([col["spindle_rpm"], col["load_torque_nm"], power_proxy])
    lube_p_mid = baselines["reg_lube"].predict(X_lube)
    lube_p_dev = col["lube_pressure_kpa"] - lube_p_mid

    axial_mid = baselines["reg_axial"].predict(col["bearing_temp_c"][:, None])
    axial_dev = col["axial_shift_mm"] - axial_mid

    extra = {
        "axial_dev": axial_dev,
        "axial_dev_sq": axial_dev ** 2,
        "rpm_sq": col["spindle_rpm"] ** 2,
        "rpm_x_vib": col["spindle_rpm"] * col["vibration_rms_g"],
        "power_proxy": power_proxy,
        "lube_p_dev": lube_p_dev,
        "lube_p_dev_sq": lube_p_dev ** 2,
        "kurt_sq": col["hf_kurtosis"] ** 2,
        "debris_log": np.log1p(np.clip(col["oil_debris_ppm"], 0.0, None)),
        "kurt_x_debris": col["hf_kurtosis"] * col["oil_debris_ppm"],
    }
    for feat_name, feat_values in extra.items():
        cols.append(feat_values)
        out_names.append(feat_name)

    return np.column_stack(cols).astype(np.float32), out_names


def main() -> None:
    # ==========================================================================
    # 1. 固定随机种子 & 加载统一分层划分数据集（树模型保留原始物理量纲，无需标准化）
    # ==========================================================================
    set_seed(SEED)
    data = load_dataset_splits(standardize=False, seed=SEED)

    X_train, y_train = data["X_train_np"], data["y_train_np"]
    X_val, y_val = data["X_val_np"], data["y_val_np"]
    X_test, y_test = data["X_test_np"], data["y_test_np"]
    feature_names = data["feature_names"]
    num_classes = data["num_classes"]

    # ==========================================================================
    # 2. 实验 5A：XGBoost (11 维原始特征) — 验证集网格搜索 + 早停
    # ==========================================================================
    print("[实验 5A：XGBoost (11 维原始特征) — 验证集网格搜索 + 早停 (max_trees=1500, patience=40)]")
    ranked = tune_xgboost(X_train, y_train, X_val, y_val, num_classes=num_classes)

    print("\n[Top-10 超参配置 (按主指标 Val Macro-F1 排序)]")
    print(
        f"{'Rank':<5} {'depth':<6} {'lr':<6} {'mcw':<5} {'lambda':<7} {'trees':>6} "
        f"{'TrAcc':>8} {'TrF1':>8} {'VaAcc':>8} {'VaF1':>8} {'VaLoss':>8}"
    )
    print("-" * 85)
    for idx, r in enumerate(ranked[:10], start=1):
        print(
            f"#{idx:<4d} {r['max_depth']:<6d} {r['learning_rate']:<6.2f} "
            f"{r['min_child_weight']:<5d} {r['reg_lambda']:<7.1f} {r['best_iteration'] + 1:>6d} "
            f"{r['train_acc'] * 100:>7.2f}% {r['train_macro_f1']:>8.4f} "
            f"{r['val_acc'] * 100:>7.2f}% {r['val_macro_f1']:>8.4f} {r['val_logloss']:>8.4f}"
        )

    best_cfg = ranked[0]
    best_gbdt = best_cfg["model"]
    best_val_acc = best_cfg["val_acc"]
    print(
        f"\n>>> 选中最优配置: max_depth={best_cfg['max_depth']}, "
        f"learning_rate={best_cfg['learning_rate']}, "
        f"min_child_weight={best_cfg['min_child_weight']}, "
        f"reg_lambda={best_cfg['reg_lambda']}, "
        f"best_trees={best_cfg['best_iteration'] + 1} "
        f"(Val Acc={best_val_acc * 100:.2f}%, "
        f"Val Macro-F1={best_cfg['val_macro_f1']:.4f}, "
        f"Val LogLoss={best_cfg['val_logloss']:.4f})"
    )

    # ==========================================================================
    # 3. 测试集盲测评估与完整报告输出
    # ==========================================================================
    test_preds = best_gbdt.predict(X_test)
    test_probs = best_gbdt.predict_proba(X_test)
    test_loss = float(log_loss(y_test, test_probs))

    xgb_metrics = evaluate_and_report(
        y_test,
        test_preds,
        num_classes=num_classes,
        loss=test_loss,
        title=(
            f"实验 5A：XGBoost (11 维原始, d={best_cfg['max_depth']}, lr={best_cfg['learning_rate']}, "
            f"mcw={best_cfg['min_child_weight']}, l2={best_cfg['reg_lambda']}, "
            f"trees={best_cfg['best_iteration'] + 1}) 最终盲测报告"
        ),
    )

    print(
        f"泛化落差 (Train - Test Macro-F1): "
        f"{best_cfg['train_macro_f1'] - xgb_metrics['macro_f1']:+.4f} "
        f"(Train F1={best_cfg['train_macro_f1']:.4f} | "
        f"Val F1={best_cfg['val_macro_f1']:.4f} | "
        f"Test F1={xgb_metrics['macro_f1']:.4f})"
    )
    print(
        f"第 1 个测试样本的 {num_classes} 类预测概率: "
        f"{[round(float(p), 4) for p in test_probs[0].tolist()]} "
        f"-> 预测类别: {int(test_preds[0])} | 真实类别: {int(y_test[0])}"
    )

    # ==========================================================================
    # 4. 特征重要性审查（Gain Importance）
    # ==========================================================================
    imp_11 = best_gbdt.feature_importances_
    order_11 = np.argsort(imp_11)[::-1]
    print("\n" + "=" * 64)
    print("[实验 5A：XGBoost (11 维原始) 特征重要性排序 (Gain)]")
    print(f"{'Rank':<6} {'Feature':<26} {'Gain Importance':>16}")
    print("-" * 50)
    hum_rank_11 = None
    for rank, i in enumerate(order_11, start=1):
        name = feature_names[i]
        if name == "ambient_humidity_pct":
            hum_rank_11 = rank
        print(f"#{rank:<5d} {name:<26} {imp_11[i]:>16.4f}")
    if hum_rank_11 is not None:
        hum_idx_11 = feature_names.index("ambient_humidity_pct")
        print(
            f"\n>>> ambient_humidity_pct 审查结果: "
            f"排名 #{hum_rank_11}/{len(feature_names)} ({imp_11[hum_idx_11]:.4f})"
        )
    print("=" * 64)

    # ==========================================================================
    # 5. 实验 5B：XGBoost + 2B 物理残差特征融合（20 维）
    # ==========================================================================
    print("\n" + "=" * 85)
    print("[实验 5B：XGBoost + 2B 物理残差特征 (20 维) — 验证集网格搜索 + 早停 (max_trees=1500, patience=40)]")
    baselines = fit_residual_baselines(X_train, feature_names)
    X_train_2b, feature_names_2b = build_2b_residual_features(X_train, feature_names, baselines)
    X_val_2b, _ = build_2b_residual_features(X_val, feature_names, baselines)
    X_test_2b, _ = build_2b_residual_features(X_test, feature_names, baselines)

    ranked_2b = tune_xgboost(X_train_2b, y_train, X_val_2b, y_val, num_classes=num_classes)

    print("\n[实验 5B Top-10 超参配置 (按主指标 Val Macro-F1 排序)]")
    print(
        f"{'Rank':<5} {'depth':<6} {'lr':<6} {'mcw':<5} {'lambda':<7} {'trees':>6} "
        f"{'TrAcc':>8} {'TrF1':>8} {'VaAcc':>8} {'VaF1':>8} {'VaLoss':>8}"
    )
    print("-" * 85)
    for idx, r in enumerate(ranked_2b[:10], start=1):
        print(
            f"#{idx:<4d} {r['max_depth']:<6d} {r['learning_rate']:<6.2f} "
            f"{r['min_child_weight']:<5d} {r['reg_lambda']:<7.1f} {r['best_iteration'] + 1:>6d} "
            f"{r['train_acc'] * 100:>7.2f}% {r['train_macro_f1']:>8.4f} "
            f"{r['val_acc'] * 100:>7.2f}% {r['val_macro_f1']:>8.4f} {r['val_logloss']:>8.4f}"
        )

    best_cfg_2b = ranked_2b[0]
    best_gbdt_2b = best_cfg_2b["model"]
    print(
        f"\n>>> 选中最优配置 (5B): max_depth={best_cfg_2b['max_depth']}, "
        f"learning_rate={best_cfg_2b['learning_rate']}, "
        f"min_child_weight={best_cfg_2b['min_child_weight']}, "
        f"reg_lambda={best_cfg_2b['reg_lambda']}, "
        f"best_trees={best_cfg_2b['best_iteration'] + 1} "
        f"(Val Acc={best_cfg_2b['val_acc'] * 100:.2f}%, "
        f"Val Macro-F1={best_cfg_2b['val_macro_f1']:.4f}, "
        f"Val LogLoss={best_cfg_2b['val_logloss']:.4f})"
    )

    test_preds_2b = best_gbdt_2b.predict(X_test_2b)
    test_probs_2b = best_gbdt_2b.predict_proba(X_test_2b)
    test_loss_2b = float(log_loss(y_test, test_probs_2b))

    xgb_2b_metrics = evaluate_and_report(
        y_test,
        test_preds_2b,
        num_classes=num_classes,
        loss=test_loss_2b,
        title=(
            f"实验 5B：XGBoost + 2B 物理残差 (20 维, d={best_cfg_2b['max_depth']}, "
            f"lr={best_cfg_2b['learning_rate']}, mcw={best_cfg_2b['min_child_weight']}, "
            f"l2={best_cfg_2b['reg_lambda']}, trees={best_cfg_2b['best_iteration'] + 1}) 最终盲测报告"
        ),
    )

    print(
        f"泛化落差 (Train - Test Macro-F1): "
        f"{best_cfg_2b['train_macro_f1'] - xgb_2b_metrics['macro_f1']:+.4f} "
        f"(Train F1={best_cfg_2b['train_macro_f1']:.4f} | "
        f"Val F1={best_cfg_2b['val_macro_f1']:.4f} | "
        f"Test F1={xgb_2b_metrics['macro_f1']:.4f})"
    )
    print(
        f"第 1 个测试样本的 {num_classes} 类预测概率: "
        f"{[round(float(p), 4) for p in test_probs_2b[0].tolist()]} "
        f"-> 预测类别: {int(test_preds_2b[0])} | 真实类别: {int(y_test[0])}"
    )

    imp_2b = best_gbdt_2b.feature_importances_
    order_2b = np.argsort(imp_2b)[::-1]
    print("\n[实验 5B：XGBoost + 2B 物理残差 Top-10 特征重要性 (Gain)]")
    print(f"{'Rank':<6} {'Feature':<26} {'Gain Importance':>16}")
    print("-" * 50)
    for rank, i in enumerate(order_2b[:10], start=1):
        print(f"#{rank:<5d} {feature_names_2b[i]:<26} {imp_2b[i]:>16.4f}")

    # 5A vs 5B 横向对比汇总表
    print("\n" + "=" * 116)
    print("[实验 5 总结：XGBoost 5A (11 维原始) vs. 5B (20 维 2B 物理残差)]")
    print(
        f"{'实验':<26} {'超参(d/lr/mcw/l2)':<18} {'Trees':>5} "
        f"{'TrF1':>7} {'VaAcc':>7} {'VaF1':>7} {'VaLoss':>7} "
        f"{'TeAcc':>7} {'TeF1':>7} {'TeLoss':>7} {'R(C1)':>7} {'R(C3)':>7} {'ΔTeF1':>7}"
    )
    print("-" * 116)
    base_te_f1 = xgb_metrics["macro_f1"]
    for label, cfg, m in [
        ("5A: XGBoost (11 维原始)", best_cfg, xgb_metrics),
        ("5B: XGBoost (20 维残差)", best_cfg_2b, xgb_2b_metrics),
    ]:
        hp = f"{cfg['max_depth']}/{cfg['learning_rate']}/{cfg['min_child_weight']}/{cfg['reg_lambda']}"
        r_c1 = m["per_class"][1]["recall"] * 100
        r_c3 = m["per_class"][3]["recall"] * 100
        te_loss = test_loss if cfg is best_cfg else test_loss_2b
        print(
            f"{label:<26} {hp:<18} {cfg['best_iteration'] + 1:>5d} "
            f"{cfg['train_macro_f1']:>7.4f} {cfg['val_acc'] * 100:>6.2f}% "
            f"{cfg['val_macro_f1']:>7.4f} {cfg['val_logloss']:>7.4f} "
            f"{m['accuracy'] * 100:>6.2f}% {m['macro_f1']:>7.4f} {te_loss:>7.4f} "
            f"{r_c1:>6.2f}% {r_c3:>6.2f}% {m['macro_f1'] - base_te_f1:>+7.4f}"
        )
    print("=" * 116)


if __name__ == "__main__":
    main()
