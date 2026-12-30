# Adult Income 收入区间预测

基于 UCI Adult Income 数据集的二分类项目，预测个体年收入是否超过 50K。
课程：2026秋《基于Python的问题解析》期末大作业。

## 数据来源

UCI Machine Learning Repository, Adult Dataset:
https://archive.ics.uci.edu/dataset/2/adult

## 运行环境

Python 3.9+，依赖 numpy、pandas、matplotlib、scikit-learn

## 复现步骤

1. 下载 adult.data 放入 data/raw/ 或项目根目录
2. 运行 src/main.py 完成数据清洗
3. 用 Jupyter 运行 EDA 和建模代码
4. 输出 processed_adult.csv、model_comparison.csv 与 figures/ 下的图形

## 主要结果

| 模型 | 测试集F1 | ROC-AUC |
|---|---|---|
| 逻辑回归 | 0.6782 | 0.9015 |
| 随机森林 | 0.7085 | 0.9131 |

## 项目链接

https://github.com/vy24jdkkn4-web/adult-income-project
