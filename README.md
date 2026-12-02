# 糖尿病风险预测与交互式演示系统

机器学习课程小组项目（沈莹莹、沈铖飞）。用三种课程内算法完成二分类建模，并部署为可交互网页。

## 一、运行方式

```bash
# 1. 安装依赖（首次）
pip install pandas numpy scikit-learn matplotlib joblib streamlit

# 2. 启动网页
cd diabetes-project
streamlit run src/app.py
```

浏览器打开命令行显示的地址（默认 http://localhost:8501）。

## 二、项目结构

```
diabetes-project/
├── data/
│   ├── diabetes_raw.csv      # 原始数据（UCI Pima，768 条）
│   └── diabetes_clean.csv    # 清洗后数据
├── src/
│   ├── 01_preprocess.py      # 数据清洗 + EDA + 划分训练测试集
│   ├── 02_train_models.py    # 三模型训练 + 调参 + 对比 + 可解释性
│   └── app.py                # Streamlit 网页
├── models/                   # 训练好的模型（含 best_model.joblib）
├── images/                   # 7 张分析图表
├── output/                   # 对比表、系数、特征重要性、元数据
└── README.md
```

## 三、复现步骤

```bash
python3 src/01_preprocess.py   # 生成 clean 数据与 EDA 图表
python3 src/02_train_models.py # 训练、调参、生成对比表与模型
streamlit run src/app.py       # 启动网页
```

## 四、数据与来源

- **数据集**：Pima Indians Diabetes Dataset
- **来源**：UCI Machine Learning Repository
  https://archive.ics.uci.edu/dataset/34/diabetes
- **本地获取链接**（因直连受限，经 ghproxy 代理）：
  https://ghproxy.net/https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv
- **规模**：768 条样本，8 个特征，标签为是否患病（500 未患病 / 268 患病）

## 五、方法与结果

- **预处理**：将 5 个生理指标中医学上不可能的 0 值视为缺失，用中位数填充；
  分层抽样 8:2 划分训练/测试集（随机种子 42）。
- **算法**：逻辑回归、KNN、决策树，均用 Pipeline 包裹标准化，5 折交叉验证 + 网格搜索调参。
- **结果**（测试集）：

| 模型 | 准确率 | 精确率 | 召回率 | F1 | ROC-AUC |
|------|-------|-------|-------|-----|---------|
| 逻辑回归 | 0.688 | 0.565 | 0.482 | 0.520 | **0.811** |
| KNN | 0.734 | 0.644 | 0.537 | 0.586 | 0.807 |
| 决策树 | **0.760** | 0.639 | **0.722** | **0.678** | 0.762 |

- **结论**：逻辑回归 ROC-AUC 最高、交叉验证最稳定，选为最佳模型；
  决策树召回率最高，适合侧重"不漏诊"的场景。血糖与 BMI 是最关键的两个特征。

## 六、网页功能

1. **交互式预测**：侧边栏选算法 → 填写 8 项身体指标 → 实时返回预测结果与概率。
2. **结果展示**：类别分布、特征对比、相关性热力图、模型对比表、ROC 曲线、决策树结构与逻辑回归系数。
3. **项目说明**：用通俗语言解释数据来源、预处理、三种算法原理与关键参数。

> 免责声明：本项目为课程学习用途，预测结果仅供参考，不能替代专业医疗诊断。
