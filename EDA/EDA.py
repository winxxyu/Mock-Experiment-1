from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "spindle_fault_diagnosis_clean.csv"
PLOT_PATH = Path(__file__).resolve().parent / "EDA.png"

df = pd.read_csv(DATA_PATH)

# 1. 检查类别分布（是否存在样本不平衡）
print("各类别样本数与占比:")
print(
    pd.DataFrame(
        {
            "count": df["fault_label"].value_counts(),
            "ratio(%)": (df["fault_label"].value_counts(normalize=True) * 100).round(2),
        }
    )
)

# 2. 构造物理交互特征：转速 * 负载扭矩（近似机械功率）
df["power_proxy"] = df["spindle_rpm"] * df["load_torque_nm"]

# 3. 按 fault_label 分组看核心特征的均值与中位数
target_cols = [
    "lube_pressure_kpa",
    "spindle_rpm",
    "load_torque_nm",
    "power_proxy",
    "axial_shift_mm",
    "hf_kurtosis",
    "oil_debris_ppm",
]
print("\n按 fault_label 分组的均值与中位数:")
print(df.groupby("fault_label")[target_cols].agg(["mean", "median"]).T)

labels = sorted(df["fault_label"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 图 1：axial_shift_mm 按 fault_label 分组的箱线图
grouped_axial = [
    df.loc[df["fault_label"] == lbl, "axial_shift_mm"].dropna() for lbl in labels
]
axes[0].boxplot(grouped_axial, tick_labels=labels)
axes[0].axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
axes[0].set_title("axial_shift_mm by fault_label")
axes[0].set_xlabel("fault_label")
axes[0].set_ylabel("axial_shift_mm")

# 图 2：lube_pressure_kpa vs (spindle_rpm * load_torque_nm)
for lbl, color in zip(labels, colors):
    sub = df[df["fault_label"] == lbl]
    axes[1].scatter(
        sub["power_proxy"],
        sub["lube_pressure_kpa"],
        label=f"label={lbl}",
        color=color,
        alpha=0.5,
        s=15,
    )
axes[1].set_title("lube_pressure_kpa vs (rpm * torque)")
axes[1].set_xlabel("spindle_rpm * load_torque_nm")
axes[1].set_ylabel("lube_pressure_kpa")
axes[1].legend(fontsize=8)

# 图 3：hf_kurtosis vs oil_debris_ppm
for lbl, color in zip(labels, colors):
    sub = df[df["fault_label"] == lbl]
    axes[2].scatter(
        sub["oil_debris_ppm"],
        sub["hf_kurtosis"],
        label=f"label={lbl}",
        color=color,
        alpha=0.5,
        s=15,
    )
axes[2].set_title("hf_kurtosis vs oil_debris_ppm")
axes[2].set_xlabel("oil_debris_ppm")
axes[2].set_ylabel("hf_kurtosis")
axes[2].legend(fontsize=8)

plt.tight_layout()
fig.savefig(PLOT_PATH, dpi=150)
plt.close(fig)
print(f"\n[图表已保存] {PLOT_PATH}")
