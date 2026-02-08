# Customer Preferences in E-Commerce: Final Capstone Report

## Executive Summary
This project studies how customer location and purchasing behavior influence product preferences in an e-commerce environment.

Using the Olist Brazilian e-commerce dataset, I built a full analysis pipeline that includes:
- Exploratory data analysis (EDA)
- Customer segmentation (k-means + PCA)
- Multiple classification models for category preference prediction
- Cross-validation and hyperparameter tuning (GridSearchCV)
- A regression track for customer spending prediction

The work is organized in two notebooks:
- **Initial report (Module 20):** [`notebooks/capstone_module20_eda_baseline.ipynb`](notebooks/capstone_module20_eda_baseline.ipynb)
- **Final technical analysis (Module 24):** [`notebooks/capstone_module24_final_analysis.ipynb`](notebooks/capstone_module24_final_analysis.ipynb)

## Business Problem
E-commerce teams need to answer three practical questions:
1. Which customer groups are most valuable?
2. Which product categories are preferred by different customer types?
3. Which operational and behavioral factors are most associated with customer preference and spending?

Without these insights, marketing and inventory decisions are often broad, inefficient, and difficult to justify.

## Research Question
How do customer demographics (location proxies), purchasing behavior, and available engagement-related proxies influence product preferences in e-commerce, and how well can machine learning models predict these preferences?

## Dataset
Primary source:
- [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

Tables used:
- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_products_dataset.csv`

Optional enrichment:
- `product_category_name_translation.csv`
- `olist_order_reviews_dataset.csv`

### Scope and Limitations
What this dataset supports well:
- Transaction behavior
- Product-category patterns
- Location-based demographic proxies (`customer_state`, region)

What it does not directly provide:
- Age/gender demographics
- Website clickstream features (time on page, click-through rate)

## Methods (Technical Overview)
1. Data cleaning and relational joins across customers, orders, items, products, and payments.
2. Customer-level feature engineering:
   - Recency, frequency, monetary behavior
   - Basket and product-diversity measures
   - Delivery and review proxies
   - Location proxies and spend tiers
3. EDA and visualization using pandas, seaborn, Matplotlib, and Plotly.
4. Classification modeling (multiple models) with weighted F1 and accuracy.
5. Cross-validation and GridSearchCV for model tuning.
6. Regression modeling for spend prediction.
7. k-means clustering and PCA for segment discovery and interpretation.

## Final Findings (Module 24)
### Data and modeling setup
- Customer-level dataset size after preparation: `94,989` customers.
- Classification modeling dataset (runtime-controlled stratified sample): `59,995` rows with 13 classes (12 top categories + `Other`).
- This setup balanced practical runtime with class coverage and produced stable cross-validation behavior.

### Classification results: preferred category prediction
Cross-validation (weighted F1 / accuracy):
- `RandomForest`: **0.2878 / 0.3395** (best)
- `DecisionTree`: 0.2174 / 0.2171
- `KNN`: 0.1818 / 0.2687
- `LogisticRegression`: 0.1501 / 0.2988
- `Dummy baseline`: 0.1356 / 0.1355

Grid search outcomes:
- Best Logistic: `C=1.0`, `class_weight=None`, CV weighted F1 = **0.1501**
- Best RandomForest: `n_estimators=350`, `max_depth=20`, `min_samples_leaf=1`, `class_weight=balanced_subsample`, CV weighted F1 = **0.2915**

Holdout performance:
- **Tuned RandomForest** (best): Accuracy = **0.3224**, Weighted F1 = **0.3064**
- Tuned Logistic: Accuracy = 0.2991, Weighted F1 = 0.1488

Interpretation:
- The tuned RandomForest clearly outperformed all alternatives.
- Class imbalance remains meaningful, but the final model moved beyond majority-class behavior and achieved useful performance across multiple categories.

### Feature influence for preference prediction
Top features by permutation importance:
- `recency_days`
- `avg_item_value`
- `avg_payment_value`
- `total_spent`
- `spend_tier`
- `avg_order_value`
- `avg_installments`
- `customer_state`
- `avg_delivery_days`
- `region`

Interpretation:
- Preference is influenced most by **recentness and spend/value behavior**, with additional contribution from **location** and **delivery experience** proxies.

### Regression results: customer spending prediction
Cross-validation:
- `LinearRegression`: RMSE = 0.7008, MAE = 0.5562, R² = 0.2507
- `RandomForestRegressor` (untuned): RMSE = 0.7199, MAE = 0.5700, R² = 0.2092

Tuned RandomForestRegressor:
- Best params: `max_depth=20`, `min_samples_leaf=3`, `n_estimators=350`
- Best CV RMSE: **0.6990**
- Holdout performance: RMSE = **0.6950**, MAE = **0.5495**, R² = **0.2618**

Interpretation:
- Spend prediction quality is moderate but consistent between CV and holdout, indicating reasonable generalization for business prioritization use-cases.

### Segmentation results: k-means + PCA
- Best cluster count by sampled silhouette: **k = 2**
- Cluster sizes:
  - Cluster 0: `91,698` customers
  - Cluster 1: `3,291` customers
- Segment profile highlights:
  - Cluster 1 is a premium-value segment:
    - `total_spent`: 1038.33 vs 134.36 (Cluster 0)
    - `avg_order_value`: 1011.40 vs 130.21
    - `avg_item_value`: 906.35 vs 119.23
  - Cluster 1 also shows slightly weaker delivery outcomes:
    - `avg_delivery_days`: 14.32 vs 11.99
    - `late_delivery_rate`: 0.10 vs 0.08

Interpretation:
- A small high-value segment drives disproportionate value and should be managed with dedicated retention and service strategies.

### Overall conclusion
- The project confirms that customer preference is driven by behavioral variables (recency, spend, order value, payment patterns) and shaped by geography.
- The final tuned RandomForest is the strongest classification model and is suitable as the project’s final preference predictor.
- Segmentation produced a clear business-relevant customer split that supports targeted actions in marketing, recommendations, and operations.

## Why the Metrics Matter
- **Weighted F1 (primary):** balances precision/recall under class imbalance.
- **Accuracy (secondary):** overall correctness, useful but insufficient alone in imbalanced multiclass problems.
- **RMSE/MAE/R² (regression):** quantify spending prediction error and explained variance.

## Business Recommendations
1. Use segment-specific campaigns instead of one-size-fits-all promotions.
2. Prioritize retention actions for high-value customers.
3. Align product assortment and promotions to region-level category preferences.
4. Improve delivery reliability for segments with higher late-delivery rates.
5. Operationalize periodic model retraining and monitoring.

## Next Steps
1. Productionize the tuned RandomForest classification model for recurring category-preference scoring.
2. Add class-imbalance strategies (reweighting, thresholding, or class-specific objectives) to improve minority-category recall.
3. Expand data with web-behavior features (session/clickstream) and demographic enrichment where available.
4. Create a business dashboard that tracks segment mix, category demand, and model performance drift over time.

## Repository Structure
- `notebooks/capstone_module20_eda_baseline.ipynb`
- `notebooks/capstone_module24_final_analysis.ipynb`
- `data/olist/`
- `requirements.txt`

## Run Instructions
1. Download Olist CSV files from Kaggle.
2. Place them in `data/olist/`.
3. Install dependencies:
   - `pip install -r requirements.txt`
4. Run notebooks in order:
   - `notebooks/capstone_module20_eda_baseline.ipynb`
   - `notebooks/capstone_module24_final_analysis.ipynb`

## Submission Checklist
- README includes business problem, methods, findings, and recommendations.
- Notebooks are clean, structured, and reproducible.
- GitHub repository contains both notebooks and README at top level.
