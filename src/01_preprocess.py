# -*- coding: utf-8 -*-
"""步骤1：数据清洗、探索性分析（EDA）与训练/测试集划分。

数据来源：UCI Pima Indians Diabetes Dataset
（经 ghproxy 代理自 https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv 获取）
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "diabetes_raw.csv")
CLEAN = os.path.join(BASE, "data", "diabetes_clean.csv")
IMGDIR = os.path.join(BASE, "images")
os.makedirs(IMGDIR, exist_ok=True)

# 中文字体（可用则设置，保证图表中文正常显示）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
# 这些指标医学上不可能为 0，0 视为缺失值
ZERO_AS_NA = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def main():
    df = pd.read_csv(DATA)
    print(f"[载入] 原始数据: {df.shape[0]} 行, {df.shape[1]} 列")
    print(f"[载入] 类别分布: {df[TARGET].value_counts().to_dict()}")

    # --- 缺失值处理：把不可能为 0 的生理指标中的 0 替换为 NaN ---
    df[ZERO_AS_NA] = df[ZERO_AS_NA].replace(0, np.nan)
    na_before = df[ZERO_AS_NA].isna().sum()
    print("[清洗] 各列缺失数量(0值转NaN后):")
    print(na_before.to_string())

    # --- 中位数填充（按类别分组的中位数更合理，这里用全局中位数保持简洁） ---
    fill_values = df[ZERO_AS_NA].median()
    df[ZERO_AS_NA] = df[ZERO_AS_NA].fillna(fill_values)
    print("[清洗] 填充中位数:", fill_values.round(2).to_dict())

    # --- 异常值检测：用 IQR 方法识别但只报告，不激进删除（保留样本量） ---
    outliers = {}
    for c in ZERO_AS_NA:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        cnt = ((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum()
        outliers[c] = int(cnt)
    print("[清洗] IQR 检测的潜在异常值数量:", outliers)

    # --- 保存清洗后数据 ---
    df.to_csv(CLEAN, index=False, encoding="utf-8-sig")
    print(f"[保存] 清洗后数据: {CLEAN}  {df.shape}")

    # --- EDA 可视化 ---
    # 图1：类别分布
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET].value_counts().sort_index()
    bars = ax.bar(["未患病 (0)", "患病 (1)"], counts.values, color=["#1D9E75", "#E24B4A"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, str(v), ha="center", fontsize=11)
    ax.set_title("Outcome distribution")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(os.path.join(IMGDIR, "01_outcome_distribution.png"), dpi=110)
    plt.close(fig)

    # 图2：各特征按类别的均值对比
    means = df.groupby(TARGET)[FEATURES].mean()
    x = np.arange(len(FEATURES))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - w / 2, means.loc[0], w, label="Not diabetic", color="#1D9E75")
    ax.bar(x + w / 2, means.loc[1], w, label="Diabetic", color="#E24B4A")
    ax.set_xticks(x)
    ax.set_xticklabels(FEATURES, rotation=30, ha="right")
    ax.legend()
    ax.set_title("Feature mean comparison by outcome")
    fig.tight_layout()
    fig.savefig(os.path.join(IMGDIR, "02_feature_means.png"), dpi=110)
    plt.close(fig)

    # 图3：关键特征分布直方图
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["Glucose", "BMI", "Age"]):
        for label, color in [(0, "#1D9E75"), (1, "#E24B4A")]:
            ax.hist(df[df[TARGET] == label][col], bins=20, alpha=0.6,
                    label=f"Outcome={label}", color=color)
        ax.set_title(col)
        ax.legend(fontsize=8)
    fig.suptitle("Key feature distributions")
    fig.tight_layout()
    fig.savefig(os.path.join(IMGDIR, "03_key_distributions.png"), dpi=110)
    plt.close(fig)

    # 图4：相关性热力图
    corr = df[FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation heatmap")
    fig.tight_layout()
    fig.savefig(os.path.join(IMGDIR, "04_correlation.png"), dpi=110)
    plt.close(fig)

    print("[完成] EDA 图表已生成 4 张")


if __name__ == "__main__":
    main()
