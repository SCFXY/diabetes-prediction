# -*- coding: utf-8 -*-
"""Streamlit 网页：糖尿病风险预测与结果展示。

运行方式：streamlit run src/app.py
功能：
  1. 交互式演示：访客填写身体指标表单，实时返回预测结果与概率
  2. 结果展示：数据探索、模型对比、混淆矩阵、特征重要性可视化
  3. 项目说明：数据来源、模型原理、关键参数，面向非专业访客
"""
import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
MODEL_DIR = os.path.join(BASE, "models")
DATA = os.path.join(BASE, "data", "diabetes_clean.csv")
RAW = os.path.join(BASE, "data", "diabetes_raw.csv")
IMGDIR = os.path.join(BASE, "images")
OUT = os.path.join(BASE, "output")

st.set_page_config(page_title="糖尿病风险预测系统", page_icon="🩺", layout="wide")

FEATURES_CN = {
    "Pregnancies": "怀孕次数",
    "Glucose": "血糖浓度 (mg/dL)",
    "BloodPressure": "血压 (mmHg)",
    "SkinThickness": "皮褶厚度 (mm)",
    "Insulin": "胰岛素 (mu U/ml)",
    "BMI": "体重指数 BMI",
    "DiabetesPedigreeFunction": "糖尿病家族函数",
    "Age": "年龄",
}
FEATURES = list(FEATURES_CN.keys())


def _train_fallback():
    """云端 sklearn 版本与本地不一致、模型加载失败时的兜底：用附带数据现场重训。"""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["Outcome"]
    candidates = {
        "LogisticRegression": Pipeline([("scaler", StandardScaler()),
                                        ("clf", LR(max_iter=1000, random_state=42))]),
        "KNN": Pipeline([("scaler", StandardScaler()),
                         ("clf", KNeighborsClassifier(n_neighbors=9))]),
        "DecisionTree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                               random_state=42),
    }
    trained = {}
    for name, est in candidates.items():
        est.fit(X, y)
        trained[name] = est
    trained["best_model"] = trained["LogisticRegression"]
    return trained


@st.cache_resource
def load_assets():
    models = {}
    try:
        for name in ["LogisticRegression", "KNN", "DecisionTree", "best_model"]:
            path = os.path.join(MODEL_DIR, f"{name}.joblib")
            if os.path.exists(path):
                models[name] = joblib.load(path)
    except Exception:
        # 跨版本反序列化失败：现场重训，保证页面可用
        models = _train_fallback()
    with open(os.path.join(OUT, "model_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return models, meta


def main():
    models, meta = load_assets()
    best = meta["best_model"]
    df = pd.read_csv(DATA)
    comparison = pd.read_csv(os.path.join(OUT, "model_comparison.csv"))

    st.title("🩺 糖尿病风险预测系统")
    st.markdown("基于机器学习课程项目 · 使用 UCI Pima Indians Diabetes 数据集 · "
                f"共 {len(df)} 条样本，{len(FEATURES)} 个特征")

    tab1, tab2, tab3 = st.tabs(["🔮 交互式预测", "📊 结果展示", "📖 项目说明"])

    # ---------- Tab 1: 交互式预测 ----------
    with tab1:
        st.header("输入身体指标，实时获得预测")
        st.caption("说明：请按照真实体检数据填写。模型基于训练数据学习到的规律给出预测，仅供课程演示，不构成医疗建议。")

        with st.sidebar:
            st.subheader("模型选择")
            model_choice = st.radio("选择使用的算法", ["best_model", "LogisticRegression", "KNN", "DecisionTree"],
                                    format_func=lambda x: "自动选择最佳模型" if x == "best_model" else x)
            st.info(f"当前最佳模型：**{best}**（按测试集 ROC-AUC 评选）")

        col1, col2 = st.columns(2)
        inputs = {}
        defaults = {
            "Pregnancies": (0, 17, 2), "Glucose": (0, 200, 120),
            "BloodPressure": (0, 130, 70), "SkinThickness": (0, 70, 29),
            "Insulin": (0, 900, 125), "BMI": (0.0, 70.0, 32.0),
            "DiabetesPedigreeFunction": (0.0, 3.0, 0.5), "Age": (10, 90, 30),
        }
        for idx, feat in enumerate(FEATURES):
            lo, hi, val = defaults[feat]
            with (col1 if idx % 2 == 0 else col2):
                if feat in ["BMI", "DiabetesPedigreeFunction"]:
                    inputs[feat] = st.number_input(FEATURES_CN[feat], min_value=float(lo),
                                                   max_value=float(hi), value=float(val), step=0.1)
                else:
                    inputs[feat] = st.number_input(FEATURES_CN[feat], min_value=int(lo),
                                                   max_value=int(hi), value=int(val))

        st.markdown("")
        if st.button("🔮 开始预测", type="primary"):
            model = models[model_choice]
            X_new = pd.DataFrame([[inputs[f] for f in FEATURES]], columns=FEATURES)
            pred = model.predict(X_new)[0]
            proba = model.predict_proba(X_new)[0][1]

            r1, r2 = st.columns(2)
            with r1:
                st.subheader("预测结果")
                if pred == 1:
                    st.error(f"**预测：可能患病**（概率 {proba:.1%}）")
                else:
                    st.success(f"**预测：未患病**（患病概率 {proba:.1%}）")
            with r2:
                st.subheader("患病概率")
                st.progress(float(proba))
                st.caption(f"使用的模型：{model_choice}")
            st.caption("⚠️ 本预测由课程项目模型给出，仅供参考，不能代替专业医疗诊断。")

    # ---------- Tab 2: 结果展示 ----------
    with tab2:
        st.header("数据探索与模型对比结果")

        st.subheader("1. 数据类别分布")
        st.image(os.path.join(IMGDIR, "01_outcome_distribution.png"), use_column_width=True)
        st.caption(f"数据集中未患病 {int((df['Outcome']==0).sum())} 条，患病 {int((df['Outcome']==1).sum())} 条。")

        st.subheader("2. 关键特征均值对比")
        st.image(os.path.join(IMGDIR, "02_feature_means.png"), use_column_width=True)
        st.caption("患病组的血糖、BMI、年龄等指标均值明显高于未患病组，说明这些特征对预测有较强指示作用。")

        st.subheader("3. 关键特征分布")
        st.image(os.path.join(IMGDIR, "03_key_distributions.png"), use_column_width=True)

        st.subheader("4. 特征相关性")
        st.image(os.path.join(IMGDIR, "04_correlation.png"), use_column_width=True)

        st.subheader("5. 三种模型对比")
        show = comparison[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_ROC_AUC"]]
        st.dataframe(show.style.highlight_max(axis=0, subset=["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_ROC_AUC"]),
                     use_container_width=True)
        st.image(os.path.join(IMGDIR, "06_model_comparison.png"), use_column_width=True)
        st.image(os.path.join(IMGDIR, "07_roc_curves.png"), use_column_width=True)
        st.markdown(f"""
        **结论分析：**
        - **逻辑回归** ROC-AUC 最高（{comparison.loc[comparison.Model=='LogisticRegression','ROC_AUC'].iloc[0]:.3f}），
          交叉验证表现也最好，综合区分能力最强，因此被选为最佳模型。
        - **决策树** 召回率最高（{comparison.loc[comparison.Model=='DecisionTree','Recall'].iloc[0]:.3f}），
          更擅长找出真正患病的人，适合侧重"不漏诊"的场景，但整体区分度略低。
        - **KNN** 各项指标居中，无需假设数据分布、实现直观，但受标准化和邻居数影响较大。
        """)

        st.subheader("6. 可解释性分析")
        st.image(os.path.join(IMGDIR, "05_decision_tree.png"), use_column_width=True)
        st.caption("决策树前三层结构：可以直观看到模型如何用血糖、BMI 等指标做判断。")
        coef = pd.read_csv(os.path.join(OUT, "logistic_coefficients.csv"), index_col=0)
        st.bar_chart(coef)
        st.caption("逻辑回归系数：血糖、BMI、怀孕次数的正向影响最大，与医学常识一致。")

    # ---------- Tab 3: 项目说明 ----------
    with tab3:
        st.header("项目说明（面向所有访客）")
        st.markdown("""
        ### 我们在做什么？
        我们用机器学习方法，根据体检指标预测一个人是否可能患有糖尿病，并把模型做成这个可以交互的网页。
        访客输入数据后，网页会调用训练好的模型，实时给出预测结果。

        ### 数据来源
        - **数据集**：Pima Indians Diabetes Dataset（皮马印第安人糖尿病数据集）
        - **来源**：UCI Machine Learning Repository（加州大学欧文分校机器学习公开数据库）
        - **获取方式**：从 UCI 公开数据仓库获取，原始链接：
          https://archive.ics.uci.edu/dataset/34/diabetes
        - **规模**：768 条记录，8 个特征，1 个标签（是否患病）

        ### 数据预处理
        数据集中部分生理指标（如血糖、胰岛素）存在 0 值，医学上不可能，我们将这些 0 值视为缺失，
        用中位数填充；随后按比例划分训练集与测试集（8:2，固定随机种子），保证结果可复现。

        ### 我们用了哪些算法？
        1. **逻辑回归**：一种经典的线性分类方法，用一条"分界线"区分两类，可解释性强。
           关键参数是正则化强度 C，控制模型复杂度、防止过拟合。
        2. **KNN（K 近邻）**：看新样本附近最近的 K 个邻居多数属于哪类，就判为哪类。
           关键参数是邻居数 K 和距离度量。
        3. **决策树**：像流程图一样一层层判断，结构可视化、容易理解。
           关键参数是树的最大深度和最小样本分裂数。

        三种算法都来自本课程，我们进行了网格搜索 + 5 折交叉验证调参，
        并用准确率、精确率、召回率、F1、ROC-AUC 全面对比。

        ### 重要声明
        本项目为课程学习用途，模型预测结果**仅供参考**，不能替代专业医疗诊断。
        """)


if __name__ == "__main__":
    main()
