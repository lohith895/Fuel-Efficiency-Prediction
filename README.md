<div align="center">

# ⛽ Fuel Efficiency Prediction

**Predicting vehicle fuel efficiency (MPG) and comparing four regression approaches, from a linear baseline to a deep neural network.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lohith895/Fuel-Efficiency-Prediction/blob/main/fuel.ipynb)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow_/_Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)

</div>

---

## 📖 Overview

The goal is to estimate a car's fuel efficiency (miles per gallon) from its engineering specs. The project builds one shared preprocessing pipeline, trains four models on the same split, and compares them on MAE, RMSE and R².

**Dataset:** [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg), loaded through Seaborn: 398 cars, 9 columns (`mpg`, `cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model_year`, `origin`, `name`).

---

## 🔬 Approach

1. **Feature engineering:** `origin` is treated as categorical; the car's **make** is extracted from `name` (e.g. `ford`, `toyota`), and `name` is dropped.
2. **Preprocessing pipeline** (`ColumnTransformer`):
   - Numeric: median imputation (for missing `horsepower`) → `StandardScaler`
   - Categorical: most-frequent imputation → `OneHotEncoder`
3. **Split:** 70% train / 15% validation / 15% test (`random_state=42`)
4. **Models**
   - Linear Regression (baseline)
   - Random Forest Regressor
   - XGBoost Regressor
   - **Deep learning regressor** (Keras Sequential: Dense 256 → Dropout 0.2 → 128 → 64 → 1, ReLU, Adam, up to 200 epochs with EarlyStopping on `val_loss`, patience 15)
5. **Artifacts:** trained models saved to `./models/`; plots and the comparison table saved to `./outputs/`

---

## 📊 Results (held-out test set)

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Linear Regression | 2.537 | 3.263 | 0.838 |
| **Random Forest** | **1.743** | **2.528** | **0.903** |
| XGBoost | 1.897 | 2.901 | 0.872 |
| Deep Learning (Keras DNN) | 2.126 | 2.682 | 0.891 |

**Takeaways**
- Every non-linear model beats the linear baseline, which confirms the non-linear link between weight / displacement / horsepower and MPG.
- On a small tabular dataset (~400 rows), **Random Forest** gives the best error. The DNN comes close on R² but needs far more tuning.
- With roughly 2.5 MPG RMSE, the best model is practically useful for estimating efficiency from specs.

---

## 🚀 Run It

**In the browser:** click *Open in Colab* above.

**Locally:**

```bash
git clone https://github.com/lohith895/Fuel-Efficiency-Prediction.git
cd Fuel-Efficiency-Prediction
pip install pandas numpy scikit-learn matplotlib seaborn joblib xgboost tensorflow jupyter
jupyter notebook fuel.ipynb
```

XGBoost and TensorFlow are optional. The notebook skips those models if the libraries aren't installed.

---

## 👨‍💻 Author

**Appala Lohith Venkata Guptha**, Software Engineer
[Portfolio](https://alohith-portfolio.vercel.app/) · [GitHub](https://github.com/lohith895)
