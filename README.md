# Comparative Performance Analysis of Different Models for Thyroid Cancer Recurrence Prediction (TCD788)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F79A3E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red.svg)](https://xgboost.readthedocs.io/)

## Project Overview
This repository contains the source code and experimental evaluation for my undergraduate thesis project titled **"Comparative Performance Analysis of Different Models for Thyroid Cancer Recurrence Prediction"**.

The goal is to accurately classify binary thyroid disease diagnosis using standard machine learning models and a novel **Stacked Model named TCD788**[cite: 1].

---

## Comparative Performance Metrics

| Model | Test Accuracy | Test Error | Precision (Class 0) | Recall (Class 0) |
| :--- | :---: | :---: | :---: | :---: |
| AdaBoost | 97.09% | 2.91% | 0.88 | 0.72 |
| Decision Tree | 98.15% | 1.85% | 0.91 | 0.84 |
| XGBoost | 98.28% | 1.72% | 0.92 | 0.84 |
| CatBoost | 98.68% | 1.32% | 0.94 | 0.88 |
| LightGBM | 99.07% | 0.93% | 0.95 | 0.93 |
| **Stacked Model TCD788** | **99.36% - 99.47%** | **0.53% - 0.64%** | **0.95 - 0.99** | **0.97 - 0.99** |

---

## Key Clinical Findings
1. **Dominant Predictive Features:** Serum `TSH`, `T3`, `FTI`, and `TT4` concentrations were consistently identified as top predictors by base tree models[cite: 1].
2. **Stacking Superiority:** The custom **Stacked Model TCD788** outperformed all individual baseline classifiers, reducing overall classification error down to **0.64%**[cite: 1].

---

## Repository Structure
```text
Thyroid-Cancer-Prediction-TCD788/
│
├── data/
│   ├── raw/
│   │   └── Thyroid_Disease_Dataset.csv
│   └── README.md
│
├── notebooks/
│   ├── 01_eda_and_preprocessing.py
│   ├── 02_baseline_models.py
│   └── 03_stacked_tcd788_evaluation.py
│
├── src/
│   ├── data_preprocessing.py
│   ├── models.py
│   └── visualization.py
│
├── .gitignore
├── requirements.txt
├── main.py
└── README.md
