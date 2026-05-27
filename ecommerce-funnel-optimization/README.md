# Predictive E-Commerce Funnel Optimization

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-brightgreen)

> **Applied Machine Learning | Product Data Science | Behavioral Analytics | Explainability**

A production-grade, end-to-end machine learning pipeline that predicts e-commerce cart abandonment, quantifies Revenue-at-Risk, and generates actionable user intervention queues. Built to the standard of a Senior Product / Growth Data Scientist.

---

## 📉 The Business Problem

Users frequently visit product pages and add items to their carts, but a significant proportion abandon them before completing a purchase. The naive solution—blanket-emailing a 10% discount to everyone who abandons a cart—destroys profit margins, as many users would have eventually purchased without the incentive.

This project solves this by:
1. **Diagnosing** funnel leakage at every user stage (`view → cart → checkout → purchase`).
2. **Predicting** the exact probability of abandonment using an XGBoost classifier.
3. **Quantifying** the **Revenue-at-Risk** from each potential abandonment.
4. **Segmenting** users into automated risk tiers (High / Medium / Low).
5. **Generating** a ranked intervention priority queue designed for CRM & Marketing automation platforms.

---

## 🧠 Architecture Flow

```text
Raw Event Logs -> Preprocessing -> Point-in-Time Feature Engineering -> XGBoost -> SHAP -> Revenue-at-Risk Queue
```

1. **Phase 1-3 (Data & Funnel):** Audit raw JSON/CSV tracking logs, fix timestamps, remove invalid tracking pixels, and construct a binary `is_abandoned` target variable based on the temporal sequence `Cart -> No Purchase`.
2. **Phase 4-5 (Features):** Engineer strict point-in-time behavioral features (e.g., `time_to_cart_mins`, `cart_additions`) and historical user features (e.g., `hist_conversion_rate`). Preprocess via Scikit-Learn `ColumnTransformer`.
3. **Phase 6-8 (Modeling):** Train Logistic Regression, Decision Trees, Random Forests, and XGBoost. Evaluate on ROC-AUC, Precision, and Recall using `scale_pos_weight` for extreme class imbalance.
4. **Phase 9-10 (Product Layer):** Extract `SHAP` values to explain *why* users churn. Calculate `Revenue-at-Risk` (Abandon Probability * Cart Value) to build a priority queue for downstream marketing tools.

---

## 🚨 Rigorous Leakage Defense

During initial modeling, tree-based models achieved a suspicious `1.000` AUC. A rigorous **Leakage Audit** revealed proxy leakage (summing `purchase` events) and time leakage (calculating global historical abandon rates using future data). 

**The Fix:** I aggressively pruned the feature space and engineered strict point-in-time features ensuring `events['timestamp'] < cart_time`. This dropped the AUC to a realistic, production-safe metric, sacrificing vanity metrics for absolute algorithmic integrity.

---

## 💼 Business Value & Deliverables

The ultimate deliverable of this pipeline is not a pickled model, but the `intervention_priority_queue.csv`. 

This output allows Product and Marketing teams to automate CRM interventions based on Expected Financial Loss:
* **High Risk (>80% prob):** Issue a 10% instant discount (Save the sale at the cost of margin).
* **Medium Risk (>50% prob):** Offer Free Shipping.
* **Low Risk (<50% prob):** Do nothing (Protect margin on users highly likely to convert natively).

---

## 📁 Project Structure

```text
ecommerce-funnel-optimization/
│
├── data/                  # Ignored in version control
│   ├── raw/               # Raw events and users
│   └── processed/         # Cleaned, joined, and split datasets
│
├── src/
│   ├── 01_data_audit.py
│   ├── 02_preprocessing.py
│   ├── 03_funnel_dataset.py
│   ├── 04_feature_engineering.py
│   ├── 05_model_prep.py
│   ├── 06_baseline_model.py
│   ├── 07_advanced_models.py
│   ├── 08_model_evaluation.py
│   ├── 09_explainability.py
│   ├── 10_advanced_extensions.py
│   └── utils.py           # Centralized paths and logging
│
├── outputs/               # Saved models (.pkl) and scaler artifacts
├── reports/               # SHAP plots, metrics, and intervention queues
└── run_pipeline.py        # Master runner script
```

## 🚀 How to Run

1. Place `events.csv` and `users.csv` into `data/raw/`
2. Execute the entire 10-phase pipeline:
```bash
python run_pipeline.py
```
3. View the final intervention queue in `reports/intervention_priority_queue.csv`
