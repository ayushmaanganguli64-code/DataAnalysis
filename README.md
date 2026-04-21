# 🛒 E-Commerce Sales Analytics Pipeline

> **Author:** Ayushmaan Ganguli  
> **Certificate:** [IBM — Data Analysis Using Python](https://www.credly.com/badges/019234c8-7a8a-4e57-b02f-d716c0c81c45) · Apr 2026  
> **Stack:** Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · SciPy

---

## 📌 Project Overview

A full-stack data analysis pipeline on 2 years of synthetic e-commerce transaction data (~5,000 orders). The project demonstrates the end-to-end workflow a data analyst performs — from raw data ingestion to actionable business insights.

### ✅ What this covers:

| Stage | Techniques Used |
|---|---|
| Data Generation | NumPy, seasonality injection, noise simulation |
| Data Cleaning | IQR outlier removal, missing value imputation |
| EDA | Descriptive stats, correlation matrix, T-test |
| Customer Segmentation | RFM analysis + KMeans clustering |
| Revenue Forecasting | Linear Regression (train/test split, RMSE, R²) |
| Visualization | 11-panel dashboard (Matplotlib + Seaborn) |
| Insight Reporting | Business recommendations + next steps |

---

## 📊 Dashboard Preview

![Dashboard](ecommerce_dashboard.png)

---

## 🗂️ Project Structure

```
ecommerce-analytics/
│
├── analysis.py              ← Full pipeline (main script)
├── ecommerce_dashboard.png  ← 11-panel visual dashboard
├── insights_report.txt      ← Auto-generated business insights
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/ecommerce-analytics.git
cd ecommerce-analytics

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy

# 3. Run the pipeline
python analysis.py
```

---

## 📈 Key Findings

- **Electronics** is the top revenue-generating category
- High discounts (≥15%) **significantly reduce** revenue (p=0.0002, T-test)
- **249 Champion customers** account for a disproportionate share of revenue — ideal for loyalty programs
- **677 At-Risk customers** need re-engagement campaigns before they churn
- **Nov–Dec** shows a strong seasonal revenue spike → Q4 is critical for ad spend
- Weekend orders have a higher average order value → weekend campaigns recommended

---

## 🧠 Techniques Demonstrated

- `pandas` — groupby, pivot tables, datetime operations, missing value handling
- `numpy` — vectorized operations, random simulation, outlier detection (IQR)
- `scipy.stats` — independent samples T-test for hypothesis testing
- `sklearn` — StandardScaler, KMeans, LinearRegression, train_test_split, RMSE, R²
- `matplotlib` + `seaborn` — heatmaps, boxplots, scatter plots, multi-panel dashboards

---

## 🔭 Future Improvements

- [ ] Replace synthetic data with real [Kaggle E-Commerce dataset](https://www.kaggle.com/datasets/carrie1/ecommerce-data)
- [ ] Add Facebook Prophet for seasonal time-series forecasting
- [ ] Build interactive Streamlit dashboard
- [ ] Deploy to HuggingFace Spaces

---

## 📜 Certificate

This project was built to demonstrate skills from the **IBM Data Analysis Using Python** certificate (Intermediate level, IBM Skills Network).
Credly-Badge: https://www.credly.com/badges/019234c8-7a8a-4e57-b02f-d716c0c81c45/public_url

