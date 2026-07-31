# 🏠 California Housing Price Predictor (Task 1)

> **Artificial Intelligence & Machine Learning - Task 1**  
> Build & Evaluate a Linear Regression Model on the California Housing Dataset with Jupyter Notebook, Executive PDF Report, Model Pickles, and an Interactive Streamlit Web Application.

---

## 📌 Project Overview

This repository contains an end-to-end Machine Learning solution for predicting median house values across California census block groups.

### Key Highlights:
- **Jupyter Notebook (`task1_ml_linear_regression.ipynb`)**: Complete workflow including data loading, Exploratory Data Analysis (EDA), 80/20 train-test split, linear regression model fitting, evaluation metrics, and residual diagnostic visualizations.
- **Executive PDF Report (`California_Housing_Linear_Regression_Report.pdf`)**: Publication-quality 3-page report summarizing dataset statistics, metric breakdowns, diagnostic plots, and future model improvement ideas.
- **Interactive Streamlit Web App (`app.py`)**: Real-time housing price prediction interface allowing users to adjust input sliders and calculate prices dynamically.
- **Model Pickles (`model.pkl`, `scaler.pkl`)**: Serialized OLS linear regression model and feature scaling pipelines.

---

## 📊 Model Evaluation Metrics

| Metric | Score | Interpretation |
| :--- | :---: | :--- |
| **MAE (Mean Absolute Error)** | `0.5332` | Average absolute prediction error is ~$53,320 |
| **RMSE (Root Mean Squared Error)** | `0.7456` | Root error penalizing larger deviations (~$74,560) |
| **R² Score (Coeff. of Determination)** | `0.5758` | Model accounts for **57.58%** of housing price variance |

---

## 🚀 Quick Start

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/ArunDhanapalan/california-housing.git
cd california-housing
pip install pandas numpy scikit-learn matplotlib seaborn jupyter reportlab streamlit
```

### 2. Train Model & Generate Deliverables
```bash
python build_artifacts.py
```

### 3. Launch Interactive Streamlit Web App
```bash
streamlit run app.py
```

---

## 📂 Repository Structure

```
.
├── task1_ml_linear_regression.ipynb      # Main Jupyter Notebook deliverable
├── California_Housing_Linear_Regression_Report.pdf # 3-page executive PDF report
├── app.py                                 # Streamlit interactive UI application
├── build_artifacts.py                     # Python script to build all artifacts & PDF
├── model.pkl                              # Saved scikit-learn model pickle
├── scaler.pkl                             # Saved StandardScaler pickle
├── charts/                                # Generated high-resolution plots
│   ├── target_distribution.png
│   ├── correlation_heatmap.png
│   ├── geographical_map.png
│   ├── actual_vs_predicted.png
│   ├── residuals_analysis.png
│   └── feature_coefficients.png
├── .gitignore
└── README.md
```

---

## 💡 Key Insights & Recommendations
1. **Median Income (`MedInc`)** is the single strongest positive predictor of home values ($\text{coef} \approx +0.43$).
2. **Geographical Positioning** (`Latitude` & `Longitude`) captures high coastal California property valuations.
3. **Future Improvements**:
   - Transition to Non-Linear Tree Models (Random Forest / XGBoost / LightGBM) to boost $R^2$.
   - Add proximity features (e.g. distance to coast, distance to major economic centers).
   - Address $500,000 target ceiling capping explicitly.

---

## 🛠️ Author
Developed as part of the **Maincrafts Technology - AI & ML Task 1**.
