import sys
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from utils import (
    SEED,
    compute_classification_metrics,
    evaluate_and_report,
    load_dataset_splits,
    set_seed,
)


# ==============================================================================
# 验证集网格搜索辅助函数（仅使用 Val Set 选型，严禁触碰 Test Set）
# ==============================================================================
def tune_random_forest(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_estimators: int = 300,
    num_classes: int | None = None,
) -> list[dict]:
    if num_classes is None:
        num_classes = int(max(np.max(y_tr), np.max(y_va))) + 1

    max_depth_grid = [10, 14, 18, None]
    min_samples_leaf_grid = [1, 2, 4]
    max_features_grid = ["sqrt", 0.5, 0.7]

    results: list[dict] = []
    for max_depth in max_depth_grid:
        for min_leaf in min_samples_leaf_grid:
            for max_feat in max_features_grid:
                rf = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_leaf,
                    max_features=max_feat,
                    random_state=SEED,
                    n_jobs=-1,
                )
                rf.fit(X_tr, y_tr)

                tr_m = compute_classification_metrics(
                    y_tr, rf.predict(X_tr), num_classes=num_classes
                )
                va_m = compute_classification_metrics(
                    y_va, rf.predict(X_va), num_classes=num_classes
                )
                results.append(
                    {
                        "n_estimators": n_estimators,
                        "max_depth": max_depth,
                        "min_samples_leaf": min_leaf,
                        "max_features": max_feat,
                        "train_acc": tr_m["accuracy"],
                        "train_macro_f1": tr_m["macro_f1"],
                        "val_acc": va_m["accuracy"],
                        "val_macro_f1": va_m["macro_f1"],
                        "model": rf,
                    }
                )

    results.sort(
        key=lambda r: (
            r["val_macro_f1"],
            r["val_acc"],
            -(999 if r["max_depth"] is None else r["max_depth"]),
            r["min_samples_leaf"],
        ),
        reverse=True,
    )
    return results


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
    # 2. 实验 4A：11 维全特征随机森林 — 验证集网格搜索
    # ==========================================================================
    print("[实验 4A：11 维全特征随机森林 — 验证集网格搜索 (n_estimators=300)]")
    ranked_11 = tune_random_forest(
        X_train, y_train, X_val, y_val, n_estimators=300, num_classes=num_classes
    )

    print("\n[11 维全特征 Top-10 超参配置 (按主指标 Val Macro-F1 排序)]")
    print(
        f"{'Rank':<5} {'max_depth':<10} {'min_leaf':<9} {'max_feat':<9} "
        f"{'TrAcc':>8} {'TrF1':>8} {'VaAcc':>8} {'VaMacroF1':>10}"
    )
    print("-" * 74)
    for idx, r in enumerate(ranked_11[:10], start=1):
        depth_str = str(r["max_depth"]) if r["max_depth"] is not None else "None"
        feat_str = str(r["max_features"])
        print(
            f"#{idx:<4d} {depth_str:<10} {r['min_samples_leaf']:<9d} {feat_str:<9} "
            f"{r['train_acc']*100:>7.2f}% {r['train_macro_f1']:>8.4f} "
            f"{r['val_acc']*100:>7.2f}% {r['val_macro_f1']:>10.4f}"
        )

    best_11 = ranked_11[0]
    best_rf = best_11["model"]
    print(
        f"\n>>> 选中最优配置 (11 维): n_estimators={best_11['n_estimators']}, "
        f"max_depth={best_11['max_depth']}, min_samples_leaf={best_11['min_samples_leaf']}, "
        f"max_features={best_11['max_features']} "
        f"(Val Acc={best_11['val_acc']*100:.2f}%, Val Macro-F1={best_11['val_macro_f1']:.4f})"
    )

    # ==========================================================================
    # 3. 测试集盲测评估
    # ==========================================================================
    test_preds = best_rf.predict(X_test)
    test_probs = best_rf.predict_proba(X_test)

    test_11 = evaluate_and_report(
        y_test,
        test_preds,
        num_classes=num_classes,
        title=(
            f"实验 4：随机森林 (11 维, n=300, d={best_11['max_depth']}, "
            f"leaf={best_11['min_samples_leaf']}, mf={best_11['max_features']}) 最终盲测报告"
        ),
    )
    print(
        f"第 1 个测试样本的 {num_classes} 类预测概率: "
        f"{[round(float(p), 4) for p in test_probs[0].tolist()]} "
        f"-> 预测类别: {int(test_preds[0])} | 真实类别: {int(y_test[0])}"
    )

    # ==========================================================================
    # 4. 特征重要性审查：内置 MDI vs. Val 集置换重要性 (Permutation Importance)
    # ==========================================================================
    mdi_scores = best_rf.feature_importances_
    mdi_order = np.argsort(mdi_scores)[::-1]
    mdi_rank_map = {feature_names[i]: rank for rank, i in enumerate(mdi_order, start=1)}

    print("\n" + "=" * 78)
    print("[4.1 随机森林内置特征重要性 (MDI / Gini Importance) 排序]")
    print(f"{'Rank':<6} {'Feature':<26} {'MDI Importance':>16}")
    print("-" * 50)
    for rank, i in enumerate(mdi_order, start=1):
        print(f"#{rank:<5d} {feature_names[i]:<26} {mdi_scores[i]:>16.4f}")

    perm = permutation_importance(
        best_rf,
        X_val,
        y_val,
        scoring="f1_macro",
        n_repeats=30,
        random_state=SEED,
        n_jobs=-1,
    )
    perm_mean = perm.importances_mean
    perm_std = perm.importances_std
    perm_order = np.argsort(perm_mean)[::-1]
    perm_rank_map = {feature_names[i]: rank for rank, i in enumerate(perm_order, start=1)}

    print("\n[4.2 验证集置换重要性 (Permutation Importance, scoring=f1_macro, n_repeats=30)]")
    print(
        f"{'PermRk':<7} {'Feature':<26} {'ΔVal Macro-F1 (mean ± std)':>28} "
        f"{'MDI Score':>10} {'MDIRk':>6}"
    )
    print("-" * 81)
    for rank, i in enumerate(perm_order, start=1):
        name = feature_names[i]
        print(
            f"#{rank:<6d} {name:<26} "
            f"{perm_mean[i]:>+12.4f} ± {perm_std[i]:<11.4f} "
            f"{mdi_scores[i]:>10.4f} #{mdi_rank_map[name]:<5d}"
        )

    hum_idx = feature_names.index("ambient_humidity_pct")
    hum_mdi_rank = mdi_rank_map["ambient_humidity_pct"]
    hum_perm_rank = perm_rank_map["ambient_humidity_pct"]
    print(
        f"\n>>> ambient_humidity_pct 审查结果: "
        f"MDI 排名 #{hum_mdi_rank}/{len(feature_names)} ({mdi_scores[hum_idx]:.4f}) | "
        f"Permutation 排名 #{hum_perm_rank}/{len(feature_names)} "
        f"({perm_mean[hum_idx]:+.4f} ± {perm_std[hum_idx]:.4f})"
    )
    print("=" * 78)

    # 4.3 保存双栏特征重要性对比图
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    mdi_plot_idx = mdi_order[::-1]
    mdi_colors = [
        "#d9534f" if feature_names[i] == "ambient_humidity_pct" else "#4c72b0"
        for i in mdi_plot_idx
    ]
    axes[0].barh(
        [feature_names[i] for i in mdi_plot_idx],
        mdi_scores[mdi_plot_idx],
        color=mdi_colors,
    )
    axes[0].set_title("Built-in Feature Importance (MDI / Gini)")
    axes[0].set_xlabel("Mean Decrease in Impurity")

    perm_plot_idx = perm_order[::-1]
    perm_colors = [
        "#d9534f" if feature_names[i] == "ambient_humidity_pct" else "#4c72b0"
        for i in perm_plot_idx
    ]
    axes[1].barh(
        [feature_names[i] for i in perm_plot_idx],
        perm_mean[perm_plot_idx],
        xerr=perm_std[perm_plot_idx],
        color=perm_colors,
        capsize=3,
    )
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Val Permutation Importance (Macro-F1, n_repeats=30)")
    axes[1].set_xlabel("Mean Decrease in Val Macro-F1")

    fig.suptitle("Random Forest Feature Importance Audit (red = ambient_humidity_pct)")
    plt.tight_layout()
    plot_path = Path(__file__).resolve().parent / "RF_feature_importances.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\n[图表已保存] {plot_path}")

    # ==========================================================================
    # 5. 消融实验：剔除 ambient_humidity_pct 后重训（11 维 -> 10 维）
    # ==========================================================================
    keep_idx = [i for i, n in enumerate(feature_names) if n != "ambient_humidity_pct"]
    X_train_10 = X_train[:, keep_idx]
    X_val_10 = X_val[:, keep_idx]
    X_test_10 = X_test[:, keep_idx]

    # 5A: 保持与 11 维完全相同的超参直接重训
    rf_10_same = RandomForestClassifier(
        n_estimators=best_11["n_estimators"],
        max_depth=best_11["max_depth"],
        min_samples_leaf=best_11["min_samples_leaf"],
        max_features=best_11["max_features"],
        random_state=SEED,
        n_jobs=-1,
    )
    rf_10_same.fit(X_train_10, y_train)
    tr_10_same = compute_classification_metrics(
        y_train, rf_10_same.predict(X_train_10), num_classes=num_classes
    )
    va_10_same = compute_classification_metrics(
        y_val, rf_10_same.predict(X_val_10), num_classes=num_classes
    )
    te_10_same = compute_classification_metrics(
        y_test, rf_10_same.predict(X_test_10), num_classes=num_classes
    )

    # 5B: 剔除湿度后在 Val Set 上重新网格微调
    ranked_10 = tune_random_forest(
        X_train_10, y_train, X_val_10, y_val, n_estimators=300, num_classes=num_classes
    )
    best_10 = ranked_10[0]
    te_10_tuned_preds = best_10["model"].predict(X_test_10)
    test_10_tuned = evaluate_and_report(
        y_test,
        te_10_tuned_preds,
        num_classes=num_classes,
        title=(
            f"实验 4 消融：剔除湿度后重新微调 RF "
            f"(10 维, n=300, d={best_10['max_depth']}, "
            f"leaf={best_10['min_samples_leaf']}, mf={best_10['max_features']})"
        ),
    )

    # 汇总对比表
    print("\n" + "=" * 98)
    print("[实验 4 消融对比：11 维全特征 vs. 剔除 ambient_humidity_pct (10 维)]")
    print(
        f"{'模型配置':<28} {'超参 (d/leaf/mf)':<17} "
        f"{'TrF1':>7} {'VaAcc':>8} {'VaF1':>8} {'TeAcc':>8} {'TeF1':>8} "
        f"{'ΔVaF1':>8} {'ΔTeF1':>8}"
    )
    print("-" * 98)

    cfg_11 = f"{best_11['max_depth']}/{best_11['min_samples_leaf']}/{best_11['max_features']}"
    cfg_10_tuned = (
        f"{best_10['max_depth']}/{best_10['min_samples_leaf']}/{best_10['max_features']}"
    )

    rows = [
        (
            "11 维全特征最优 RF",
            cfg_11,
            best_11["train_macro_f1"],
            best_11["val_acc"],
            best_11["val_macro_f1"],
            test_11["accuracy"],
            test_11["macro_f1"],
        ),
        (
            "10 维剔除湿度 (同超参重训)",
            cfg_11,
            tr_10_same["macro_f1"],
            va_10_same["accuracy"],
            va_10_same["macro_f1"],
            te_10_same["accuracy"],
            te_10_same["macro_f1"],
        ),
        (
            "10 维剔除湿度 (Val 重新微调)",
            cfg_10_tuned,
            best_10["train_macro_f1"],
            best_10["val_acc"],
            best_10["val_macro_f1"],
            test_10_tuned["accuracy"],
            test_10_tuned["macro_f1"],
        ),
    ]
    base_va_f1 = best_11["val_macro_f1"]
    base_te_f1 = test_11["macro_f1"]
    for label, cfg, tr_f1, va_acc, va_f1, te_acc, te_f1 in rows:
        print(
            f"{label:<28} {cfg:<17} "
            f"{tr_f1:>7.4f} {va_acc*100:>7.2f}% {va_f1:>8.4f} "
            f"{te_acc*100:>7.2f}% {te_f1:>8.4f} "
            f"{va_f1 - base_va_f1:>+8.4f} {te_f1 - base_te_f1:>+8.4f}"
        )
    print("=" * 98)


if __name__ == "__main__":
    main()
