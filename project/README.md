# CUMCM 2025 C题：NIPT 时点选择与胎儿异常判定

## 项目简介

本项目是 **2025 高教社杯全国大学生数学建模竞赛 C 题“ NIPT 的时点选择与胎儿的异常判定”** 的 AI/Codex 辅助建模实现。项目使用 Python 对样本数据进行数据预处理、统计分析、BMI 分组优化、达标概率建模和女胎异常判定建模。

主要任务包括：

- 分析男胎 Y 染色体浓度与孕周、BMI 等因素的关系；
- 基于 BMI 分组选择 NIPT 最佳检测时点；
- 综合身高、体重、年龄、测序质量等因素建立 Y 染色体达标概率模型；
- 针对女胎建立染色体异常判定模型；
- 使用 AI/Codex 辅助完成建模、代码实现和结果整理。

## 题目背景简述

NIPT，即无创产前检测，通过分析孕妇外周血中的胎儿游离 DNA 片段，对胎儿染色体异常风险进行筛查。男胎检测中通常关注 Y 染色体浓度是否达到 4%；女胎检测中重点关注 13、18、21 号染色体非整倍体异常。若检测时间过早，胎儿 DNA 浓度可能不足，影响检测准确性；若检测过晚，则可能增加孕妇和胎儿的潜在风险。因此，需要合理选择 NIPT 检测时点，并建立异常判定方法。

## 项目结构

```text
.
├── data/
│   └── 附件 - 副本.xlsx
├── src/
│   ├── data_preprocess.py
│   ├── problem1_model.py
│   ├── problem2_grouping.py
│   ├── problem3_multifactor.py
│   ├── problem4_female_classification.py
│   └── utils.py
├── outputs/
│   ├── figures/
│   └── tables/
├── main.py
├── requirements.txt
└── README.md
```

## 数据说明

项目默认读取：

```text
data/附件 - 副本.xlsx
```

该 Excel 文件包含两个工作表：

1. `男胎检测数据`
2. `女胎检测数据`

注意：模型结果主要用于数学建模教学演示和方法验证，不应直接作为临床结论。

## 模块说明

| 文件 | 功能 |
|---|---|
| `src/data_preprocess.py` | 数据读取、中文列名清理、孕周转换、标签构造、缺失值统计和基础图表输出 |
| `src/problem1_model.py` | 男胎 Y 染色体浓度相关性分析、OLS 回归、显著性检验、VIF 和残差诊断 |
| `src/problem2_grouping.py` | 基于 BMI 的经验分组、优化分组、风险函数搜索和检测误差分析 |
| `src/problem3_multifactor.py` | Logistic 回归、随机森林、Y 浓度达标概率预测和多因素最佳时点优化 |
| `src/problem4_female_classification.py` | 女胎异常规则判定、Logistic 分类、随机森林分类和特征重要性分析 |
| `src/utils.py` | 路径配置、孕周解析、保存表格和图表等通用函数 |
| `main.py` | 统一运行入口，依次执行预处理和四个问题的建模流程 |

## 环境依赖

建议使用 **Python 3.9+**。

安装依赖：

```bash
pip install -r requirements.txt
```

主要依赖包括：

```text
pandas
numpy
scipy
statsmodels
scikit-learn
matplotlib
openpyxl
```

## 快速开始

```bash
git clone <repo-url>
cd <repo-name>
pip install -r requirements.txt
python main.py
```

运行前请确认数据文件已放置在：

```text
data/附件 - 副本.xlsx
```

运行完成后，结果表保存在：

```text
outputs/tables/
```

图表保存在：

```text
outputs/figures/
```

## 输出结果

程序运行后会生成描述统计表、缺失值统计表、相关性分析结果、回归模型结果、BMI 分组结果、NIPT 最佳时点结果、检测误差模拟结果、女胎异常判定结果、模型评价指标和可视化图表。

主要输出文件示例：

```text
outputs/tables/male_describe.xlsx
outputs/tables/female_describe.xlsx
outputs/tables/missing_summary.xlsx
outputs/tables/problem1_correlation.xlsx
outputs/tables/problem1_regression_summary.xlsx
outputs/tables/problem2_optimized_groups.xlsx
outputs/tables/problem2_error_analysis.xlsx
outputs/tables/problem3_model_metrics.xlsx
outputs/tables/problem3_best_timing.xlsx
outputs/tables/problem4_model_metrics.xlsx
outputs/tables/problem4_predictions.xlsx
outputs/figures/
```

## 建模方法概述

### 问题1：相关性分析与多元线性回归

使用 Pearson 和 Spearman 相关性分析检验 Y 染色体浓度与孕周数、BMI 等变量的相关关系；进一步建立 OLS 回归模型，输出回归系数、显著性检验、AIC/BIC、VIF 和残差诊断图。考虑到同一孕妇可能多次检测，模型额外提供按孕妇代码聚类的稳健标准误。

### 问题2：BMI 分组与风险函数优化

将男胎数据汇总到孕妇层面，使用平均 BMI 作为分组依据。方法一采用题目参考 BMI 区间进行经验分组；方法二对连续 BMI 区间进行优化搜索，风险函数综合考虑检测时点风险和未达标概率，并通过 Monte Carlo 模拟分析检测误差对最佳时点的影响。

### 问题3：综合多因素达标概率模型

以 `Y染色体浓度 >= 0.04` 为达标标签，使用孕周、BMI、年龄、身高、体重、GC 含量、读段质量指标和 IVF 妊娠方式等变量建立 Logistic 回归模型，并使用随机森林作为对比模型。模型预测给定孕周下的达标概率，再结合风险函数确定各 BMI 组最佳 NIPT 时点。

### 问题4：女胎异常判定模型

先建立基于 13、18、21 号染色体 Z 值的医学规则判定基线，再使用 Logistic 回归和随机森林建立异常分类模型。模型输出 Accuracy、Precision、Recall、F1、ROC-AUC、混淆矩阵和特征重要性，并提供 `predict_female_abnormality(new_data)` 函数用于新样本异常概率预测和风险因素解释。

## 可复现性说明

项目中的随机过程已统一设置随机种子，核心常量为：

```python
RANDOM_STATE = 2025
```

若后续扩展模型或新增随机算法，建议继续显式设置 `random_state`，以保证结果可复现。

## 重要说明和限制

- 本项目仅用于数学建模教学和竞赛方法演示；
- 当前使用的是裁剪后的部分样本，样本量有限；
- 输出结果不能作为真实医疗诊断依据；
- NIPT 临床判断应以专业医疗机构和医生意见为准；
- 上传 GitHub 前应确认数据文件是否允许公开；
- 若数据涉及隐私、版权或竞赛附件发布限制，请不要公开上传原始 Excel 文件。

## GitHub 使用建议

如计划上传到 GitHub，建议新增 `.gitignore`：

```gitignore
__pycache__/
*.pyc
data/*.xlsx
outputs/
```

如不上传数据文件，可保留目录并添加 `data/README.md`，说明用户需要自行将 `附件 - 副本.xlsx` 放入 `data/` 目录。

## 免责声明

本项目的所有模型、代码和结果仅服务于数学建模竞赛训练、课程教学和方法复现。任何与医学筛查、诊断、治疗相关的实际决策，均应由专业医疗机构和执业医生完成。
