# -*- coding: utf-8 -*-
"""步骤2：三种课程内算法建模 + 网格搜索交叉验证调参 + 对比评估 + 可解释性。

算法：逻辑回归、KNN、决策树
评价：Accuracy / Precision / Recall / F1 / ROC-AUC + 混淆矩阵
"""
import os
import json
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "diabetes_clean.csv")
MODEL_DIR = os.path.join(BASE, "models")
IMGDIR = os.path.join(BASE, "images")
OUT = os.path.join(BASE, "output")
for d in (MODEL_DIR, IMGDIR, OUT):
    os.makedirs(d, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
RANDOM_STATE = 42


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES]
    y = df[TARGET]

    # 科学划分：分层抽样，固定随机种子，8:2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f"[划分] 训练集 {X_train.shape[0]} 条, 测试集 {X_test.shape[0]} 条 (分层, seed={RANDOM_STATE})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 每个模型都用 Pipeline 把标准化包进去，避免数据泄漏
    models = {
        "LogisticRegression": {
            "pipe": Pipeline([("scaler", StandardScaler()),
                              ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
            "grid": {"clf__C": [0.01, 0.1, 1, 10, 100]},
        },
        "KNN": {
            "pipe": Pipeline([("scaler", StandardScaler()),
                              ("clf", KNeighborsClassifier())]),
            "grid": {"clf__n_neighbors": [3, 5, 7, 9, 11, 15],
                     "clf__weights": ["uniform", "distance"]},
        },
        "DecisionTree": {
            "pipe": Pipeline([("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            "grid": {"clf__max_depth": [3, 5, 7, 10, None],
                     "clf__min_samples_split": [2, 5, 10],
                     "clf__criterion": ["gini", "entropy"]},
        },
    }

    results = []
    fitted = {}
    roc_data = {}

    for name, spec in models.items():
        print(f"\n=== 调参 {name} ===")
        gs = GridSearchCV(spec["pipe"], spec["grid"], cv=cv,
                          scoring="roc_auc", n_jobs=-1, verbose=0)
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        fitted[name] = best
        print(f"最佳参数: {gs.best_params_}")
        print(f"交叉验证 ROC-AUC: {gs.best_score_:.4f}")

        pred = best.predict(X_test)
        proba = best.predict_proba(X_test)[:, 1]
        metrics = {
            "Model": name,
            "BestParams": str(gs.best_params_),
            "CV_ROC_AUC": round(gs.best_score_, 4),
            "Accuracy": round(accuracy_score(y_test, pred), 4),
            "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "F1": round(f1_score(y_test, pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, proba), 4),
        }
        results.append(metrics)
        roc_data[name] = roc_curve(y_test, proba)

        # 保存模型
        joblib.dump(best, os.path.join(MODEL_DIR, f"{name}.joblib"))

        if name == "LogisticRegression":
            clf = best.named_steps["clf"]
            coef = pd.Series(clf.coef_[0], index=FEATURES).sort_values(key=abs, ascending=False)
            coef.to_csv(os.path.join(OUT, "logistic_coefficients.csv"), header=["coefficient"])
            print("逻辑回归系数(绝对值降序):", coef.round(3).to_dict())

        if name == "DecisionTree":
            clf = best.named_steps["clf"]
            imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
            imp.to_csv(os.path.join(OUT, "decision_tree_importance.csv"), header=["importance"])
            print("决策树特征重要性:", imp.round(3).to_dict())
            # 树结构可视化（限制深度以便阅读）
            vis = DecisionTreeClassifier(**{k.replace("clf__", ""): v for k, v in gs.best_params_.items()
                                             if k.replace("clf__", "") in ["max_depth", "min_samples_split", "criterion"]},
                                         random_state=RANDOM_STATE)
            vis.fit(X_train, y_train)
            fig, ax = plt.subplots(figsize=(14, 8))
            plot_tree(vis, feature_names=FEATURES, class_names=["No", "Yes"],
                      filled=True, rounded=True, fontsize=8, ax=ax, max_depth=3)
            ax.set_title("Decision Tree structure (first 3 levels)")
            fig.tight_layout()
            fig.savefig(os.path.join(IMGDIR, "05_decision_tree.png"), dpi=110)
            plt.close(fig)

    # 结果表
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 模型对比（测试集） ===")
    display_cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "CV_ROC_AUC"]
    print(res_df[display_cols].to_string(index=False))

    best_name = res_df.sort_values("ROC_AUC", ascending=False).iloc[0]["Model"]
    print(f"\n[结论] 按测试集 ROC-AUC，最佳模型为: {best_name}")
    joblib.dump(fitted[best_name], os.path.join(MODEL_DIR, "best_model.joblib"))

    # 保存最佳模型对应的 scaler 使用情况与特征顺序，供网页使用
    with open(os.path.join(OUT, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "features": FEATURES,
                   "random_state": RANDOM_STATE, "test_size": 0.2,
                   "train_n": int(X_train.shape[0]), "test_n": int(X_test.shape[0])},
                  f, ensure_ascii=False, indent=2)

    # 图6：模型指标分组柱状图
    metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    plot_df = res_df.set_index("Model")[metric_cols]
    ax = plot_df.plot(kind="bar", figsize=(10, 5), rot=15)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on test set")
    ax.legend(loc="lower right", fontsize=8)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(os.path.join(IMGDIR, "06_model_comparison.png"), dpi=110)
    plt.close(fig)

    # 图7：ROC 曲线
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (fpr, tpr, _) in roc_data.items():
        auc_val = res_df.loc[res_df["Model"] == name, "ROC_AUC"].iloc[0]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(IMGDIR, "07_roc_curves.png"), dpi=110)
    plt.close(fig)

    # 混淆矩阵（最佳模型）
    best_pred = fitted[best_name].predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    print(f"\n最佳模型 {best_name} 混淆矩阵:\n{cm}")
    print(f"\n分类报告:\n{classification_report(y_test, best_pred)}")

    print("\n[完成] 模型、对比表、图表均已保存")


if __name__ == "__main__":
    main()
