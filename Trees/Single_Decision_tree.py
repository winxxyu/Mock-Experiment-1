import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.tree import DecisionTreeClassifier

from utils import (
    SEED,
    compute_classification_metrics,
    evaluate_and_report,
    load_dataset_splits,
    set_seed,
)

# ==============================================================================
# 1. 固定随机种子 & 加载统一分层划分数据集（树模型对单调缩放不敏感，保留原始物理量纲）
# ==============================================================================
set_seed(SEED)
data = load_dataset_splits(standardize=False, seed=SEED)

X_train, y_train = data["X_train_np"], data["y_train_np"]
X_val, y_val = data["X_val_np"], data["y_val_np"]
X_test, y_test = data["X_test_np"], data["y_test_np"]
feature_names = data["feature_names"]
num_classes = data["num_classes"]


# ==============================================================================
# 2. 实验 3A：自由生长未剪枝决策树（观察高方差 / 典型过拟合现象）
# ==============================================================================
dt_3a = DecisionTreeClassifier(random_state=SEED)
dt_3a.fit(X_train, y_train)

train_3a = compute_classification_metrics(
    y_train, dt_3a.predict(X_train), num_classes=num_classes
)
val_3a = compute_classification_metrics(
    y_val, dt_3a.predict(X_val), num_classes=num_classes
)
test_preds_3a = dt_3a.predict(X_test)
test_3a = compute_classification_metrics(
    y_test, test_preds_3a, num_classes=num_classes
)

print("=" * 72)
print("[实验 3A：自由生长未剪枝决策树 — 过拟合（高方差）诊断]")
print(
    f"树结构规模 : 实际深度 = {dt_3a.get_depth()} | 叶子节点数 = {dt_3a.get_n_leaves()}"
)
print(
    f"Train 表现 : Train Acc = {train_3a['accuracy']*100:6.2f}% | "
    f"Train Macro-F1 = {train_3a['macro_f1']:.4f}"
)
print(
    f"Val   表现 : Val   Acc = {val_3a['accuracy']*100:6.2f}% | "
    f"Val   Macro-F1 = {val_3a['macro_f1']:.4f}"
)
print(
    f"Test  表现 : Test  Acc = {test_3a['accuracy']*100:6.2f}% | "
    f"Test  Macro-F1 = {test_3a['macro_f1']:.4f}"
)
print(
    f"泛化落差   : Train - Test Macro-F1 = "
    f"{(train_3a['macro_f1'] - test_3a['macro_f1']):+.4f} "
    f"(Acc 落差 {(train_3a['accuracy'] - test_3a['accuracy'])*100:+.2f}%)"
)
print("=" * 72)

evaluate_and_report(
    y_test,
    test_preds_3a,
    num_classes=num_classes,
    title="实验 3A：未剪枝决策树 (自由生长) 测试集盲测报告",
)


# ==============================================================================
# 3. 实验 3B：在 Val Set 上网格搜索剪枝超参（max_depth: 4~14, min_samples_leaf: 1,3,5,10）
# ==============================================================================
max_depth_grid = list(range(4, 15))
min_samples_leaf_grid = [1, 3, 5, 10]

results = []
val_f1_table: dict[tuple[int, int], float] = {}

for max_depth in max_depth_grid:
    for min_leaf in min_samples_leaf_grid:
        clf = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            random_state=SEED,
        )
        clf.fit(X_train, y_train)

        tr_m = compute_classification_metrics(
            y_train, clf.predict(X_train), num_classes=num_classes
        )
        va_m = compute_classification_metrics(
            y_val, clf.predict(X_val), num_classes=num_classes
        )

        val_f1_table[(max_depth, min_leaf)] = va_m["macro_f1"]
        results.append(
            {
                "max_depth": max_depth,
                "min_samples_leaf": min_leaf,
                "actual_depth": clf.get_depth(),
                "n_leaves": clf.get_n_leaves(),
                "train_acc": tr_m["accuracy"],
                "train_macro_f1": tr_m["macro_f1"],
                "val_acc": va_m["accuracy"],
                "val_macro_f1": va_m["macro_f1"],
                "model": clf,
            }
        )

# 3.1 打印二维网格的 Val Macro-F1 矩阵（直观观察偏差-方差随深度的变化）
print("\n[实验 3B：验证集网格搜索 Val Macro-F1 矩阵 (行=max_depth, 列=min_samples_leaf)]")
header = f"{'max_depth':<11}" + "".join(f"{f'leaf={lf}':>11}" for lf in min_samples_leaf_grid)
print(header)
print("-" * len(header))
for d in max_depth_grid:
    row_str = "".join(f"{val_f1_table[(d, lf)]:>11.4f}" for lf in min_samples_leaf_grid)
    print(f"{d:<11d}{row_str}")

# 3.2 按 Val Macro-F1 排序展示 Top-10 候选配置（平局时优先更高 Val Acc、更少叶子、更浅树深）
ranked_results = sorted(
    results,
    key=lambda r: (r["val_macro_f1"], r["val_acc"], -r["n_leaves"], -r["actual_depth"]),
    reverse=True,
)

print("\n[实验 3B：验证集 Top-10 剪枝配置明细]")
print(
    f"{'Rank':<5} {'max_depth':<10} {'min_leaf':<9} {'depth':>5} {'leaves':>7} "
    f"{'TrAcc':>8} {'TrF1':>8} {'VaAcc':>8} {'VaMacroF1':>10}"
)
print("-" * 78)
for idx, r in enumerate(ranked_results[:10], start=1):
    print(
        f"#{idx:<4d} {r['max_depth']:<10d} {r['min_samples_leaf']:<9d} "
        f"{r['actual_depth']:>5d} {r['n_leaves']:>7d} "
        f"{r['train_acc']*100:>7.2f}% {r['train_macro_f1']:>8.4f} "
        f"{r['val_acc']*100:>7.2f}% {r['val_macro_f1']:>10.4f}"
    )

# 3.3 严格基于 Val Macro-F1 选出最优剪枝模型，再在 Test Set 上做最终盲测
best_3b = ranked_results[0]
dt_3b = best_3b["model"]

print(
    f"\n>>> 3B 选中最优配置: max_depth={best_3b['max_depth']}, "
    f"min_samples_leaf={best_3b['min_samples_leaf']} "
    f"(实际深度={best_3b['actual_depth']}, 叶子数={best_3b['n_leaves']}, "
    f"Val Macro-F1={best_3b['val_macro_f1']:.4f})"
)

test_preds_3b = dt_3b.predict(X_test)
test_3b = evaluate_and_report(
    y_test,
    test_preds_3b,
    num_classes=num_classes,
    title=(
        f"实验 3B：剪枝调优决策树 "
        f"(max_depth={best_3b['max_depth']}, min_samples_leaf={best_3b['min_samples_leaf']}) "
        f"测试集盲测报告"
    ),
)


# ==============================================================================
# 4. 3A vs 3B 偏差-方差诊断汇总 & 特征重要性
# ==============================================================================
gap_3a = train_3a["macro_f1"] - test_3a["macro_f1"]
gap_3b = best_3b["train_macro_f1"] - test_3b["macro_f1"]

print("\n" + "=" * 86)
print("[实验 3 总结：3A（自由生长） vs 3B（验证集剪枝）偏差-方差对比]")
print(
    f"{'模型配置':<28} {'深度':>4} {'叶子数':>6} "
    f"{'TrainAcc':>9} {'TrainF1':>8} {'ValF1':>8} {'TestAcc':>9} {'TestF1':>8} {'Train-Test':>10}"
)
print("-" * 86)
print(
    f"{'3A: 未剪枝 (None, leaf=1)':<28} "
    f"{dt_3a.get_depth():>4d} {dt_3a.get_n_leaves():>6d} "
    f"{train_3a['accuracy']*100:>8.2f}% {train_3a['macro_f1']:>8.4f} "
    f"{val_3a['macro_f1']:>8.4f} {test_3a['accuracy']*100:>8.2f}% "
    f"{test_3a['macro_f1']:>8.4f} {gap_3a:>+10.4f}"
)
cfg_3b_label = f"3B: 剪枝 (d={best_3b['max_depth']}, leaf={best_3b['min_samples_leaf']})"
print(
    f"{cfg_3b_label:<28} "
    f"{best_3b['actual_depth']:>4d} {best_3b['n_leaves']:>6d} "
    f"{best_3b['train_acc']*100:>8.2f}% {best_3b['train_macro_f1']:>8.4f} "
    f"{best_3b['val_macro_f1']:>8.4f} {test_3b['accuracy']*100:>8.2f}% "
    f"{test_3b['macro_f1']:>8.4f} {gap_3b:>+10.4f}"
)
print("=" * 86)

print("\n[3B 最优剪枝树特征重要性排序 (Feature Importances)]")
importances = sorted(
    zip(feature_names, dt_3b.feature_importances_),
    key=lambda x: x[1],
    reverse=True,
)
for name, score in importances:
    print(f"  {name:<25} {score:.4f}")
