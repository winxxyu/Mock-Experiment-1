# Multi-Sensor Fault Diagnosis for High-Speed Precision Motorized Spindles: Benchmark & Model Selection

**English** | [简体中文](./README.zh-CN.md)

> **Benchmark Type**: **Synthetic Physics-Informed Benchmark**  
> **Experiment Date**: 2026-12-19 ~ 2026-12-20  
> **Dataset**: `spindle_fault_diagnosis_clean.csv` (2,000 samples × 11 features + 4 fault classes)  
> **Split Protocol**: Stratified `8:1:1` (`Train=1,600 / Val=200 / Test=200`, isolated `torch.Generator(seed=42)`)  
> **Primary Metric**: `Test Macro-F1` (complemented by high-risk minority class `Class 3: Lubrication_Anomaly` Recall)

---

## Executive Summary

This benchmark systematically evaluates **4-class early fault diagnosis** for high-speed precision CNC motorized spindles under varying speed and load conditions (Synthetic Physics-Informed Benchmark). On the exact same strictly stratified, zero-leakage test set (`N=200`), we compare **11 experimental configurations** spanning **linear baselines, polynomial / physics-informed feature engineering, single decision trees, Random Forest (Bagging), XGBoost (GBDT / Boosting), and a native PyTorch MLP**, including two key ablation studies and a physics-residual × GBDT fusion experiment.

- **Key Quantitative Results**: The pure linear logistic regression baseline underfits nonlinearly coupled boundaries (`Test Macro-F1 = 0.7710`; exact L-BFGS solution `0.7809`). Nonlinear models raise `Test Macro-F1` by **+0.15 to +0.17**: degree-2 polynomial expansion (`2A`, 77D) reaches `0.9338`, physics-informed residuals (`2B`, 20D) reaches `0.9258`, Random Forest (`RF`, 300 trees) reaches `0.9256`, 3-layer PyTorch MLP reaches `0.9381`, raw 11D XGBoost (`5A`) reaches `0.9400`, and XGBoost + 2B physics residuals (`5B`, 20D) reaches **`0.9427`** (highest point estimate). Note that on a 200-sample test split (1 sample = `0.5%` accuracy; binomial SE at `94%` ≈ `±1.7%`), the top models (`0.9338 ~ 0.9427`) differ by only 1–2 samples and are **statistically comparable**.
- **Key Geometric Insight**: In raw coordinates, axis-aligned tree splits perform strongly on the "reverse-L two-branch" bearing wear region (`Class 1`, `RF` achieves `42/44 = 95.45%` Recall), while smooth/quadratic models (`MLP` and `2B`) perform strongly on the "45° diagonal double-wing" lubrication anomaly (`Class 3`, `23/24 = 95.83%` Recall). Feeding `2B` physics residuals into XGBoost (`5B`) aligns the diagonal boundaries with axis-parallel splits, combining **`Class 1 = 95.45%` (`42/44`) and `Class 3 = 95.83%` (`23/24`)** while cutting tree count by ~65% compared to `5A` (`654 → 228` trees) and raising `Val Macro-F1` to `0.9215`.
- **Deployment Trade-offs**: Because the top models have statistically comparable overall accuracy, selection depends on deployment constraints—**`XGBoost 5B (20D physics residuals)`** for balanced fault-class recall and compact boosted trees; **`3-Layer PyTorch MLP`** for feature-engineering-free end-to-end calibration (`Test Loss = 0.1902`); **`2B Physics-Residual LR`** for compact, interpretable PLC deployment (only **84 parameters**, 74% fewer features than `2A`); and **`XGBoost 5A (11D raw)`** or **`10D RF (humidity removed)`** for zero-preprocessing deployment on raw sensor readings.

---

## 1. Problem Formulation, Dataset Profile & Evaluation Protocol

### 1.1 Task & Feature Profile
This dataset is a **Synthetic Physics-Informed Benchmark** simulating a multi-sensor test rig for high-speed precision motorized spindles, intentionally incorporating nonlinear electromechanical couplings and an uninformative environmental noise column to rigorously test model inductive biases and feature engineering value. Basic cleaning has already been applied (no `NaN`/`Inf`, 2,000 shuffled samples). The 11 continuous features span roughly **6 orders of magnitude** (`spindle_rpm` at $10^4$ vs. `axial_shift_mm` at $10^{-2}$):

| Feature Name | Physical Meaning | Unit | Measured Range | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `spindle_rpm` | Real-time spindle speed | `rpm` | `2000 ~ 17980` | Operating condition ($10^3 \sim 10^4$ scale) |
| `load_torque_nm` | Cutting load torque | `N·m` | `10.06 ~ 82.00` | Operating condition |
| `vibration_rms_g` | Radial RMS vibration acceleration | `g` | `0.080 ~ 4.579` | Nonlinearly affected by speed & resonance |
| `hf_kurtosis` | High-frequency impact kurtosis | dimensionless | `1.500 ~ 10.301` | Sensitive to transient high-freq impacts |
| `bearing_temp_c` | Front bearing outer-ring temperature | `°C` | `28.00 ~ 118.00` | Driven by thermal load & lubrication cooling |
| `motor_current_a` | Spindle drive phase current | `A` | `3.34 ~ 38.00` | Reflects output power & parasitic drag |
| `acoustic_emission_db` | High-frequency acoustic emission energy | `dB` | `46.91 ~ 86.03` | Sensitive to micro-cracks & dry friction |
| `lube_pressure_kpa` | Oil-air lubrication supply pressure | `kPa` | `95.0 ~ 520.0` | Must match power; too low/high is anomalous |
| `oil_debris_ppm` | Return-oil metallic wear debris | `ppm` | `20.26 ~ 240.47` | Reflects fatigue spalling & wear accumulation |
| `axial_shift_mm` | Signed axial micro-displacement | `mm` | `-0.04007 ~ +0.04796` | Bidirectional reading ($10^{-2}$ scale) |
| `ambient_humidity_pct` | Test-chamber relative humidity | `%` | `25.0 ~ 85.0` | Auxiliary environmental channel |

### 1.2 Target Class Distribution (Mild Class Imbalance)

| Label | Class Name | Physical State | Total Samples (Ratio) | Test Samples |
| :---: | :--- | :--- | :---: | :---: |
| `0` | `Normal` | Normal operation (including transient cutting fluctuations) | 960 (48.0%) | 96 |
| `1` | `Bearing_Wear` | Bearing fatigue wear (early micro-pitting + later spalling) | 440 (22.0%) | 44 |
| `2` | `Rotor_Imbalance` | Rotor dynamic imbalance & shaft misalignment | 360 (18.0%) | 36 |
| `3` | `Lubrication_Anomaly` | Lubrication anomaly (high-risk minority: under-pressure dry friction / over-pressure churning) | 240 (12.0%) | 24 |

### 1.3 Evaluation Metric Rationale
Accuracy alone is misleading under a `48% / 22% / 18% / 12%` distribution—predicting `Normal` for every sample still achieves `48.00%` accuracy (see Ablation A in Section 5.1). We therefore enforce a two-tier evaluation criterion:
1. **Primary metric — `Test Macro-F1`**: Assigns equal weight to all 4 classes to fairly evaluate balanced diagnostic capability.
2. **Operational guardrail — Recall on minority `Class 3` and complex mechanical `Class 2`**: Missing a lubrication anomaly (`Class 3`) risks thermal seizure and catastrophic spindle damage, making false negatives far costlier than false-positive inspections.

---

## 2. Exploratory Data Analysis (EDA) & Geometric Hypotheses

Before building nonlinear models, [EDA.py](./EDA/EDA.py) plots three core physical relationships that immediately expose nonlinear geometries impossible for a single linear hyperplane to separate:

![EDA Key Physical Feature Distributions](./EDA/EDA.png)

1. **Left (`axial_shift_mm` boxplot) — "Same mean, bidirectional spread"**: `Class 0/1/3` cluster near zero (`-0.02 ~ +0.02 mm`), whereas `Class 2` keeps its median near `0` while fanning out symmetrically in both directions (`-0.040 ~ +0.048 mm`). A single linear threshold captures at most one tail, **losing roughly half of `Class 2` theoretically**.
2. **Center (`lube_pressure_kpa` vs. `spindle_rpm * load_torque_nm`) — "Diagonal band with upper/lower wings"**: Normal states (`0/1/2`) lie along a sloped power-proxy band `rpm * torque`, while high-risk `Class 3` (cyan) brackets both **above (over-pressure churning)** and **below (under-pressure dry friction)** the band. Separating both wings requires a quadratic deviation term or smooth nonlinear surface.
3. **Right (`hf_kurtosis` vs. `oil_debris_ppm`) — "Reverse-L two-branch"**: `Class 1` (red) evolves in two stages—early micro-pitting with **high kurtosis, low debris** (top-left branch) and later spalling with **lower kurtosis, high debris** (bottom-right branch)—wrapping around `0/2/3` in the lower-left corner. This calls for quadratic interactions or orthogonal piecewise tree splits.

> **Core Experimental Hypothesis**: Pure linear models will fail heavily on `Class 2` and `Class 3`. Introducing second-order features (`2A` / `2B`), tree ensembles (`RF` / `XGBoost`), or `MLP` should yield substantial `Macro-F1` gains, with complementary advantages across `Class 1` (reverse-L) and `Class 3` (diagonal wings) dictated by boundary geometry. Feeding `2B` residual features into `XGBoost` should unify both advantages.

---

## 3. Experimental Protocol & Zero-Leakage Guarantee

To guarantee a **strictly fair apples-to-apples comparison**, every experiment script imports [utils.py](./utils.py):

1. **Unified Stratified Split**: An isolated `torch.Generator().manual_seed(42)` performs stratified `8:1:1` splitting (`Train=1,600 / Val=200 / Test=200`), preventing global RNG drift and guaranteeing **all 11 configurations are evaluated on the exact same 200 test samples**.
2. **Train-Only Fitting**:
   - Z-score mean and std (`Logistic_Regression.py`, `Neural_network.py`) are computed solely on `X_train`, then applied to `Val` / `Test`;
   - Degree-2 `PolynomialFeatures` and secondary `StandardScaler` (`Polynomial/2A.py`) are `fit` solely on `X_train`;
   - `2B` residual linear baseline regressors (`reg_lube`, `reg_axial`) in both `Polynomial/2B.py` and `Trees/GBDT.py` (Experiment `5B`, imported by `ablation_and_error_analysis.py`) are fit as **full-training-set global linear baselines** strictly on `X_train_np` (including fault samples; not filtered to `y == 0`), with `Val` / `Test` receiving `predict` only;
   - Tree models (`Single_Decision_tree.py`, `RandomForest.py`, `GBDT.py`) set `standardize=False` to preserve raw physical units and interpretable split thresholds.
3. **Strict `Val` vs. `Test` Separation**: Hyperparameter grid search, `XGBoost` early stopping, validation permutation importance, and MLP best-checkpoint selection (`copy.deepcopy(model.state_dict())`) **only observe `Val Set`**. `Test Set` is touched exactly once after model selection.

### Repository Structure

| File Path | Responsibility |
| :--- | :--- |
| [utils.py](./utils.py) | Seed control, stratified `8:1:1` split, Train-only standardization, full multi-class metrics & confusion matrix reporter |
| [requirements.txt](./requirements.txt) | Core cross-platform Python dependencies (6 packages) |
| [EDA/EDA.py](./EDA/EDA.py) | Class balance audit, power-proxy construction, and 3-panel nonlinear geometry plot (`EDA/EDA.png`) |
| [Logistic_Regression.py](./Logistic_Regression.py) | 11D linear baseline (PyTorch `SGD+Momentum` cross-checked against exact `sklearn L-BFGS` solution) |
| [Polynomial/2A.py](./Polynomial/2A.py) | 77D full degree-2 polynomial LR + Top-15 / Bottom-10 weight analysis (`2A_top15_features.png`) |
| [Polynomial/2B.py](./Polynomial/2B.py) | 20D compact physics-informed residual feature engineering LR |
| [Trees/Single_Decision_tree.py](./Trees/Single_Decision_tree.py) | Unpruned tree (`3A`) vs. validation-pruned tree (`3B`) bias-variance diagnostic |
| [Trees/RandomForest.py](./Trees/RandomForest.py) | 300-tree RF tuning, MDI vs. Val permutation importance audit (`RF_feature_importances.png`), and humidity ablation |
| [Trees/GBDT.py](./Trees/GBDT.py) | XGBoost grid search + early stopping (`5A`: 11D raw + Gain importance audit; `5B`: 20D `2B` physics-residual fusion) |
| [Neural_network.py](./Neural_network.py) | Native PyTorch 3-layer MLP (`11→128→64→32→4` + `Dropout` + `AdamW` + Val Loss checkpointing) |
| [ablation_and_error_analysis.py](./ablation_and_error_analysis.py) | MLP standardization ablation (`std=True` vs. `False`) and 6-model (`MLP`/`2A`/`2B`/`RF`/`5A`/`5B`) shared error-set attribution |

---

## 4. Full Benchmark Comparison & Results Analysis

### 4.1 Master Test-Set Comparison Table (`N=200`)

| Model Family | Configuration | Features | Params / Trees | Val Loss / VaF1 | Test Loss | Test Acc | **Test Macro-F1** | W-F1 | R(C0) | R(C1) | R(C2) | R(C3) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Baseline | PyTorch LR (`SGD+Mom`) | 11 | 48 | `0.4702` | `0.5941` | 80.00% | **0.7710** | 0.7944 | 92.71% | 79.55% | 58.33% | 62.50% |
| Linear Baseline | sklearn LR (`L-BFGS`) | 11 | 48 | `0.4705` | `0.5958` | 80.50% | **0.7809** | 0.8001 | 92.71% | 79.55% | 58.33% | 66.67% |
| Decision Tree | Decision Tree 3B (pruned `d=14, leaf=10`) | 11 | 50 leaves | VaF1 `0.8516` | — | 87.50% | **0.8586** | 0.8737 | 90.62% | 93.18% | 83.33% | 70.83% |
| Decision Tree | Decision Tree 3A (unpruned `d=21`) | 11 | 150 leaves | VaF1 `0.8108` | — | 89.00% | **0.8825** | 0.8892 | 93.75% | 90.91% | 77.78% | 83.33% |
| Tree Ensemble (Bagging) | **Random Forest (11D)** | 11 | 300 trees (`d=18, leaf=1`) | VaF1 `0.8954` | — | 93.00% | **0.9256** | 0.9296 | 96.88% | **95.45%** | 86.11% | 83.33% |
| Tree Ensemble (Bagging) | Random Forest (10D, no humidity) | 10 | 300 trees (`d=14, leaf=2`) | VaF1 `0.8971` | — | 92.50% | **0.9204** | 0.9245 | 96.88% | **95.45%** | 83.33% | 83.33% |
| Feature Eng. | **Polynomial LR 2B (physics residuals)** | **20** | **84** | `0.1932` | `0.1907` | 92.50% | **0.9258** | 0.9250 | 93.75% | 90.91% | 88.89% | **95.83%** |
| Feature Eng. | **Polynomial LR 2A (full degree-2)** | 77 | 312 | `0.1733` | `0.1937` | 93.50% | **0.9338** | 0.9349 | 96.88% | 90.91% | **91.67%** | 87.50% |
| Neural Network | **3-Layer PyTorch MLP (`std=True`)** | 11 | 12,004 | **`0.1597`** | **`0.1902`** | 93.50% | **0.9381** | 0.9349 | 96.88% | 90.91% | 86.11% | **95.83%** |
| Tree Ensemble (Boosting) | **XGBoost 5A (11D raw)** | 11 | 654 trees (`d=3, lr=0.03`) | VaF1 `0.9067` / `0.2373` | `0.2038` | **94.00%** | **0.9400** | 0.9399 | 96.88% | 93.18% | 88.89% | 91.67% |
| Physics Residuals × Boosting | **XGBoost 5B (20D `2B` residuals)** | **20** | 228 trees (`d=3, lr=0.05`) | VaF1 **`0.9215`** / `0.2421` | `0.2027` | **94.00%** | **`0.9427`** | **0.9401** | 94.79% | **95.45%** | 88.89% | **95.83%** |

> *Notes: (1) Both `Neural_network.py` (which prints the epoch-30 snapshot `Val Loss = 0.1642`) and `ablation_and_error_analysis.py` select the exact same best checkpoint at epoch 18 (`Val Loss = 0.1597`), yielding identical blind test results (`Test Loss = 0.1902`, `Acc = 93.50%`, `Macro-F1 = 0.9381`). (2) Given `N=200` test samples (1 sample = `0.50%` accuracy; binomial SE at `94%` ≈ `±1.7%`), the top four models (`0.9338 ~ 0.9427`) differ by 1–2 test samples and should be interpreted as statistically comparable rather than strictly ranked by the third decimal place.*

### 4.2 Side-by-Side `4×4` Confusion Matrices for 6 Representative Models (Rows = True, Cols = Pred)

```text
[1] Linear Baseline (PyTorch LR, F1=0.7710)     [2] 2B Physics-Residual LR (F1=0.9258)
True\Pred   P0   P1   P2   P3                   True\Pred   P0   P1   P2   P3
True 0      89    4    0    3                   True 0      90    4    0    2
True 1       9   35    0    0                   True 1       3   40    1    0
True 2      14    1   21    0  <- 14 missed     True 2       4    0   32    0
True 3       6    2    1   15  <- 9 missed      True 3       1    0    0   23  <- only 1 missed

[3] Random Forest (11D, F1=0.9256)              [4] 3-Layer PyTorch MLP (F1=0.9381)
True\Pred   P0   P1   P2   P3                   True\Pred   P0   P1   P2   P3
True 0      93    3    0    0                   True 0      93    3    0    0
True 1       2   42    0    0  <- only 2 missed True 1       4   40    0    0
True 2       4    1   31    0                   True 2       4    1   31    0
True 3       4    0    0   20  <- 4 missed      True 3       1    0    0   23  <- only 1 missed

[5] XGBoost 5A (11D raw, F1=0.9400)             [6] XGBoost 5B (20D residuals, F1=0.9427)
True\Pred   P0   P1   P2   P3                   True\Pred   P0   P1   P2   P3
True 0      93    3    0    0                   True 0      91    4    0    1
True 1       2   41    1    0                   True 1       2   42    0    0  <- only 2 missed
True 2       4    0   32    0                   True 2       4    0   32    0
True 3       2    0    0   22  <- 100% Prec.    True 3       1    0    0   23  <- only 1 missed
```

### 4.3 Results Analysis

#### (1) Linear Baseline (`0.7710`) → Full Degree-2 Polynomial `2A` (`0.9338`)
Keeping the exact same single-layer `nn.Linear` architecture and only expanding inputs from 11D to 77D degree-2 features lifts `Test Macro-F1` by **`+0.1628`**, putting a linear-in-parameters model on par with the 12,004-parameter 3-layer MLP. Inspecting the Top-15 weights at `2A`'s best validation checkpoint directly aligns with our EDA hypotheses:

![2A Model Top-15 Feature Weights](./Polynomial/2A_top15_features.png)

- **#1 `axial_shift_mm^2`**: Folds `Class 2`'s symmetric positive/negative spread into a monotonic magnitude;
- **#2 `lube_pressure_kpa^2`**: Captures `Class 3`'s upper/lower oil-pressure wings;
- **#3, #4, #11 `lube_p × oil_debris`, `bearing_temp × lube_p`, `motor_current × lube_p`**: Distinguish under-pressure dry friction (high temp, high debris) from over-pressure churning (high current, cooler bearing);
- **#5, #6, #14 `hf_kurtosis × oil_debris`, `oil_debris^2`, `hf_kurtosis^2`**: Fit `Class 1`'s reverse-L two-stage wear trajectory;
- **Meanwhile**, none of the **12 features involving `ambient_humidity_pct`** enter the Top-15.

#### (2) Blind Expansion `2A` (77D / 312 params) vs. Physics-Informed `2B` (20D / 84 params)
By retaining the 10 active sensors and injecting 10 domain-informed terms (`lube_p_dev_sq`, `axial_dev_sq`, `log1p(debris)`, etc.), `2B`:
- Cuts feature dimensionality by **74.0%** (`77 → 20`) with just **0.70%** of the MLP's parameter count (`84 vs. 12,004`);
- Maintains comparable test calibration (`Test Loss = 0.1907` vs. `2A`'s `0.1937`) with smooth validation convergence;
- Raises high-risk minority **`Class 3` Recall from `87.50%` (`21/24`) to `95.83%` (`23/24`)** via explicit `lube_p_dev_sq` (matching the 3-layer MLP).

#### (3) Single Decision Trees (`3A` / `3B`) vs. Random Forest (`0.9256`): Bias-Variance Trade-off
- **Unpruned `3A`** grows to **depth 21 with 150 leaves**, exhibiting classic high-variance overfitting: `Train Acc = 100.00%` vs. `Val Macro-F1 = 0.8108` (`Train - Test Macro-F1` gap = **`+0.1175`**).
- **Pruned `3B`** (`max_depth=14, min_samples_leaf=10`) lifts `Val Macro-F1` to `0.8516` and shrinks the gap to `+0.0340`, yet `min_samples_leaf=10` is overly restrictive for the ~192-sample split-wing `Class 3` in training, dropping `Class 3` Test Recall from `83.33%` to `70.83%`.
- **Random Forest (300 trees)** selects `max_depth=18, min_samples_leaf=1, max_features="sqrt"` on validation—confirming the ensemble principle of **deep trees (low bias) + bootstrap row & random column averaging (low variance)**—lifting `Test Macro-F1` to **`0.9256`**.

#### (4) Boundary Geometry Comparison: `RF` vs. `MLP` vs. `2B`
- **On `Class 1` (reverse-L two-branch)**: `Random Forest` reaches `95.45%` Recall (`42/44`), slightly ahead of `MLP` / `2A` / `2B` (`40/44 = 90.91%`). Axis-aligned splits wrap a right-angle L-region naturally using two orthogonal cuts (`hf_kurtosis` and `oil_debris_ppm`).
- **On `Class 3` (45° diagonal wings)**: `Random Forest` drops to `83.33%` (`20/24`), trailing `MLP` and `2B` (`23/24 = 95.83%`), because axis-aligned trees must approximate a sloped boundary with staircase splits in sparse minority regions.

#### (5) Bagging (`RF`) vs. Boosting (`XGBoost 5A`) vs. Physics-Residual Fusion (`XGBoost 5B`)
- **Deep Bagging vs. Shallow Boosting**: Unlike `RF`'s deep parallel trees (`d=18`) targeting variance reduction, `XGBoost` consistently selects **shallow trees (`d=3`) + low learning rate (`lr=0.03~0.05`) + row/column subsampling (`0.8`) + early stopping (`patience=40`)** to sequentially fit residuals and reduce bias.
- **`5A` (11D raw)**: Without handcrafted features, `XGBoost 5A` (`654` trees) improves `Class 3` Recall over `RF` (`20/24 → 22/24`, `91.67%` at `100.00%` Precision), reaching `Test Acc = 94.00%` and `Test Macro-F1 = 0.9400`—statistically on par with the 3-layer MLP (`0.9381`, a 1-sample difference on `N=200`).
- **Shared-`Val` Methodology Check**: `Trees/GBDT.py` evaluates 48 hyperparameter configurations using the same 200-sample `Val Set` for both `early_stopping_rounds=40` and Top-1 selection. While zero `Test` leakage occurs, reusing a small validation set can theoretically induce validation optimism. Empirically, **neither `5A` (`Val F1=0.9067 < Test F1=0.9400`) nor `5B` (`Val F1=0.9215 < Test F1=0.9427`) overfits `Val`**.
- **`5B` (20D `2B` residuals × `XGBoost`)**: Under Gain importance, the top two features are the quadratic physics residuals from `2B`—**`#1 axial_dev_sq (0.1534)` and `#2 lube_p_dev_sq (0.1448)`**. While `5B`'s test-set point-estimate edge over `5A` (`0.9427` vs. `0.9400`, `Δ = +0.0027`) and `MLP` (`0.9381`) lies within small-sample noise on `N=200`, the structural benefits are clear: `5B` raises `Val Macro-F1` (`0.9067 → 0.9215`), cuts ensemble size by **65%** (`654 → 228` trees), narrows the `Train - Test Macro-F1` gap (`+0.0538 → +0.0379`), and matches both `RF` on `Class 1` (`42/44`, `95.45%`) and `MLP`/`2B` on `Class 3` (`23/24`, `95.83%`).

> *Engineering note: On macOS, importing both `torch` and `xgboost` can load two incompatible `libomp.dylib` runtimes and trigger a segfault (`exit 139`). Line 7 of [Trees/GBDT.py](./Trees/GBDT.py) sets `OMP_NUM_THREADS=1` prior to imports (paired with `n_jobs=1`) to avoid this issue.*

---

## 5. Key Ablation Studies & Cross-Model Error Diagnosis

### 5.1 Ablation A: MLP Z-Score Standardization (`standardize=True` vs. `False`)

Measured by [ablation_and_error_analysis.py](./ablation_and_error_analysis.py) with identical architecture, seed, and optimizer (`AdamW, lr=1e-3, weight_decay=1e-2`):

| Setting | Best Epoch | Best Val Loss | Test Loss | Test Acc | **Test Macro-F1** | W-F1 | R(C0) | R(C1) | R(C2) | R(C3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MLP (std=True)`** | 18 | **`0.1597`** | **`0.1902`** | **93.50%** | **`0.9381`** | **0.9349** | 96.9% | 90.9% | 86.1% | 95.8% |
| `MLP (std=False)` | 98 | `1.2485` | `1.2485` | 48.00% | **`0.1622`** | 0.3114 | 100.0% | **0.0%** | **0.0%** | **0.0%** |

- **Root Cause**: Without Train-only Z-score standardization, the **$10^6\times$ scale disparity** between `spindle_rpm` ($10^4$) and `axial_shift_mm` ($10^{-2}$) lets `spindle_rpm` completely dominate first-layer activations and gradients, drowning out small-magnitude fault cues. Combined with `ReLU` saturation, optimization collapses to predicting the majority prior **`Class 0` for 200/200 test samples**.

### 5.2 Ablation B: Redundant Environmental Feature Audit (`ambient_humidity_pct`)

[Trees/RandomForest.py](./Trees/RandomForest.py) evaluates both built-in impurity importance (MDI) and validation Permutation Importance (`scoring="f1_macro", n_repeats=30`):

![Random Forest Feature Importance Audit](./Trees/RF_feature_importances.png)

- **Consistent Evidence Across Models**: `ambient_humidity_pct` ranks lowest **`#11/11` in `RF` MDI (`0.0177`)**, **`#11/11` in `Val` Permutation Importance (`ΔVal Macro-F1 = +0.0043 ± 0.0045`, error bar spanning zero)**, has zero humidity-related terms in `2A`'s Top-15 weights, and again ranks **`#11/11` in `XGBoost 5A` Gain importance (`0.0191`)**.
- **Removal Verification**: Dropping humidity to 10D and retuning `RF` on validation (`d=14, leaf=2, mf=sqrt`) leaves performance effectively unchanged within sampling noise: `Val Macro-F1` shifts from `0.8954` to `0.8971` (`+0.0016`) and `Test Macro-F1` shifts from `0.9256` to `0.9204` (1 borderline `Class 2` sample: `31 → 30`). This confirms `ambient_humidity_pct` carries no useful predictive signal and can be safely dropped to reduce instrumentation overhead.

### 5.3 Cross-Model Error Agreement & Shared Hard-Sample Attribution

Error agreement distribution across all **6 nonlinear models (`MLP`, `Poly 2A`, `Poly 2B`, `RF`, `XGBoost 5A`, `XGBoost 5B`)** on the 200 test samples (reproduced via [ablation_and_error_analysis.py](./ablation_and_error_analysis.py), which directly imports the validation tuning routines from `Trees/RandomForest.py` and `Trees/GBDT.py`):

| Models Wrong | Test Samples | Share | Interpretation |
| :---: | :---: | :---: | :--- |
| **`0/6` wrong** | **173** | **86.5%** | Consistently correct across all 6 nonlinear models |
| `1/6` wrong | 9 | 4.5% | Isolated single-model boundary difference |
| `2/6` wrong | 6 | 3.0% | Minor family preference difference |
| `3/6` wrong | 4 | 2.0% | Split borderline cases across model families |
| `4/6` wrong | 0 | 0.0% | — |
| `5/6` wrong | 2 | 1.0% | Heavily overlapping edge cases |
| **`6/6` wrong** | **6** | **3.0%** | **Likely irreducible overlap (Bayes error region)** |

The **12 samples misclassified by `≥ 3/6` models** (ordered by agreement count, `6/6` first):

| CSV Row | Wrong | True | `MLP/2A/2B/RF/5A/5B` | `RPM` | `Torque` | `Vib` | `Kurt` | `Temp` | `LubeP` | `Debris` | `Axial` | `LubeDev` | `AxDev` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `000334` | **6/6** | 2 | `0/0/0/0/0/0` | 3889 | 31.87 | 0.936 | 3.284 | 44.78 | 170.9 | 57.67 | `+0.00025` | `-51.3` | `+0.00291` |
| `000511` | **6/6** | 2 | `0/0/0/0/0/0` | 5279 | 50.59 | 0.706 | 5.434 | 46.58 | 186.5 | 44.79 | `+0.00026` | `-55.5` | `+0.00240` |
| `000629` | **6/6** | 0 | `1/1/1/1/1/1` | 2379 | 75.24 | 0.516 | **6.339** | 42.06 | 231.0 | 48.77 | `-0.00831` | `+3.4` | `-0.00486` |
| `000705` | **6/6** | 3 | `0/0/0/0/0/0` | 13262 | **10.38** | 1.956 | 2.291 | 42.70 | 290.5 | 41.49 | `-0.00852` | **`+58.5`** | `-0.00526` |
| `001594` | **6/6** | 1 | `0/0/0/0/0/0` | 5920 | 62.51 | 1.303 | 5.508 | 52.08 | 210.9 | **31.59** | `+0.00582` | `-45.1` | `+0.00638` |
| `001675` | **6/6** | 0 | `1/1/1/1/1/1` | 8944 | 16.03 | 1.811 | **6.046** | 47.40 | 228.1 | 40.60 | `+0.00091` | `-1.0` | `+0.00282` |
| `000058` | 5/6 | 2 | `0/2/0/0/0/0` | 4147 | 59.64 | 1.289 | 3.443 | 47.77 | 231.2 | 36.18 | `-0.00839` | `-7.1` | `-0.00659` |
| `001207` | 5/6 | 0 | `1/0/1/1/1/1` | 10365 | 81.94 | 2.460 | **6.749** | 58.09 | 298.9 | 68.70 | `+0.00235` | `-23.8` | `+0.00118` |
| `000548` | 3/6 | 1 | `1/2/2/1/2/1` | 5847 | 51.95 | 0.763 | 6.598 | 39.57 | 241.7 | 29.98 | `+0.01224` | `-5.6` | `+0.01640` |
| `001186` | 3/6 | 1 | `0/1/1/0/1/0` | 2835 | 51.16 | 0.706 | 5.105 | 49.46 | 235.7 | 90.09 | `-0.00328` | `+11.9` | `-0.00197` |
| `001436` | 3/6 | 1 | `0/0/0/1/1/1` | 2046 | 73.28 | 0.824 | 6.288 | 35.32 | 217.0 | 37.67 | `+0.00179` | `-6.5` | `+0.00718` |
| `001812` | 3/6 | 2 | `2/0/2/0/0/2` | 9481 | 72.28 | 2.203 | 2.920 | 51.90 | 322.5 | 49.27 | `+0.01360` | `+22.1` | `+0.01421` |

**Physical attribution of the 6 universally misclassified (`6/6`) samples reveals three overlapping boundaries** (while split `3/6` samples highlight inductive-bias differences, e.g., `001436` is caught by all three tree models `RF`/`5A`/`5B` and missed by `MLP`/`2A`/`2B`, whereas `001812` is caught by `MLP` and the residual models `2B`/`5B`):
1. **Normal transient cutting impacts vs. early micro-pitting (`CSV 0629`, `1675`, and 5/6 case `1207`)**: True `0 (Normal)`, yet elevated kurtosis (`6.05 ~ 6.75`) with modest debris (`40.6 ~ 68.7 ppm`) places them squarely inside the early `Class 1` feature zone for any static single-frame snapshot.
2. **Weak low-speed imbalance + noise cancelling axial displacement (`CSV 0334`, `0511`)**: True `2 (Rotor_Imbalance)`, but low RPM (`3,889 ~ 5,279`, centrifugal force $\propto \text{RPM}^2$) and measured `axial_shift_mm ≈ +0.00025 mm` push vibration and current back into normal operating ranges.
3. **Mild pressure deviation at light load & nascent wear (`CSV 0705`, `1594`)**: `0705` (true `3`) runs at very low torque (`10.38 N·m`) with slight over-pressure (`LubeDev = +58.5 kPa`) before noticeable thermal/current drag appears; `1594` (true `1`) has low debris (`31.59 ppm`) and modest kurtosis (`5.51`) on the borderline between nascent wear and normal variance.

> **Takeaway**: This `3% ~ 5%` shared error stems from single-frame sensor noise and incipient-fault overlap, indicating **`Test Macro-F1 ≈ 0.94` is very close to the single-frame Bayes ceiling**. Stacking deeper MLPs or larger ensembles offers diminishing returns—breaking past this ceiling requires **new physical information (e.g., temporal trends / rates of change)**.

---

## 6. Scenario-Based Model Selection & Future Roadmap

### 6.1 Multi-Objective Deployment Decision Matrix

| Deployment Scenario | Recommended Model | Selection Rationale | Required Operational Safeguards |
| :--- | :--- | :--- | :--- |
| **Balanced performance & dual fault-class recall** | **XGBoost 5B (20D physics residuals)** | Highest point estimate (`Test Macro-F1 = 0.9427`, `Val Macro-F1 = 0.9215`, `Test Acc = 94.00%`); strong recall on both `Class 1` (`95.45%`) & `Class 3` (`95.83%`) using 228 shallow trees | Benchmark fits global linear baselines on full `X_train`; in production (especially under asymmetric faults), fit/refit `reg_lube` and `reg_axial` on healthy-spindle calibration data (`y == 0`) |
| **End-to-end neural / probability calibration** | **3-Layer PyTorch MLP** | No manual feature engineering; lowest `Test Loss` (`0.1902`) and `Val Loss` (`0.1597`); comparable `Test Macro-F1` (`0.9381`) with `Class 3` Recall `95.83%` | Enforce strict versioning of online Z-score scaler stats (see Section 5.1 collapse warning); monitor input drift |
| **Edge PLC / extreme compactness & interpretability** | **2B Physics-Residual LR** | Only **20 features & 84 parameters** (<0.7% of MLP), easily compiled to a few lines of C on a PLC; transparent physical weights; `Class 3` Recall `95.83%` | Maintain `reg_lube` and `reg_axial` baseline calibrations identically to `5B` (prefer healthy-only `y == 0` in production) |
| **Zero-feature-engineering / rapid & noisy delivery** | **XGBoost 5A (11D)** / **10D RF (no humidity)** | No scaling or residual baselines required; `XGBoost 5A` reaches `0.9400` raw (`Class 3` Precision `100.00%`); `10D RF` achieves `95.45%` Recall on `Class 1` | Pair `RF` with a rule-based threshold fallback for `Class 3`; humidity can also be dropped from `5A` to reduce sensor cost |

### 6.2 Next Steps & Research Roadmap

1. **Nested Cross-Validation (Stratified K-Fold)**: Replace the single 200-sample `Val Set` (used for both early stopping and model selection) with 5-Fold Stratified CV in subsequent iterations or larger datasets to reduce selection variance and compute confidence intervals across model families.
2. **Cost-Sensitive Thresholding for High-Risk Faults**: Apply higher `Class 3` weights in `CrossEntropyLoss` / `sample_weight` (or lower the `P(Class 3)` alarm threshold) to trade modest false-positive inspections for near-`100%` lubrication-anomaly recall.
3. **From Static Snapshots to Time-Series Monitoring**: Address the single-frame overlaps in Section 5.3 (transient impacts vs. sustained pitting) by introducing rolling-window statistics and temporal slopes ($dT/dt$, $d(\text{debris})/dt$, kurtosis exceedance duration) when sequential sampling is available.

---

## 7. Quickstart & Reproduction

### 7.1 Environment Setup

```bash
python3 -m venv .venv

# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 7.2 Reproduce All Experiments

```bash
python EDA/EDA.py
python Logistic_Regression.py
python Polynomial/2A.py
python Polynomial/2B.py
python Trees/Single_Decision_tree.py
python Trees/RandomForest.py
python Trees/GBDT.py
python Neural_network.py
python ablation_and_error_analysis.py
```

---

## AI-Assisted Learning Disclosure

This project was created as a hands-on exercise to apply, test, and reinforce my machine learning fundamentals—identifying gaps through end-to-end experimentation rather than relying solely on passive study. AI tools were extensively used during development, including implementing core code modules (such as `utils.py`, EDA scripts, and tree-based model scripts), assisting with parts of the remaining scripts, brainstorming benchmark design, plotting, and refining documentation. All experiments were executed locally, and I have reviewed, reproduced, and worked through the methodology, code, and reported results to ensure I understand them.

---

*All reported metrics are produced under the same stratified split protocol (`SEED=42`, `Train=1,600 / Val=200 / Test=200`) and are fully reproducible across platforms.*
