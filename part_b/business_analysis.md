# Part B: Business Case Analysis

## B1. Problem Formulation

### (a) Formulation as an ML Problem
Target Variable:** `items_sold` (Continuous numerical variable).
Input Features:** * *Store attributes:* store_size, location_type, monthly_footfall, competition_density, customer_demographics.
    Temporal features:* month, is_weekend, is_festival.
    Promotion details:* promotion_type.
ML Problem Type:** Supervised Regression. 
Justification:** We are trying to predict a continuous numerical quantity (the volume of items sold). Because we have historical data with the actual outcomes (labeled data), it is a supervised learning task. 

### (b) Target Variable Selection: Sales Volume vs. Revenue
Using `items_sold` (volume) is more reliable than revenue because revenue is heavily confounded by the promotion's discount depth and item prices. For example, a "Flat Discount" might drive a massive spike in items sold but lower overall revenue due to slashed prices, while selling one high-ticket item at full price skews revenue upwards without reflecting true footfall or promotional success. 
Broader ML Principle:** The target variable must directly align with the specific business objective being modeled (in this case, "maximizing the number of items sold") and should be isolated from confounding variables (like price variance) to prevent the model from learning the wrong patterns.

### (c) Alternative Modeling Strategy to a Global Model
Instead of a single global model, I propose a **Cluster-then-Predict strategy**. 
1.Justification:** Urban stores behave fundamentally differently from rural ones. A single model might dilute these strong regional signals by averaging them out.
2.Implementation:** First, apply an unsupervised clustering algorithm (like K-Means) on the store attributes (footfall, size, location_type) to group similar stores (e.g., "High-traffic Urban" vs. "Low-competition Rural"). Then, train a separate regression model for each cluster. This allows the models to learn specialized, localized responses to promotions.

---

## B2. Data and EDA Strategy

### (a) Data Joining and Grain
Joining Strategy:** I would start with the `calendar` table as the base to ensure every day/month is accounted for. I would perform a LEFT JOIN with the `transactions` table (on Date), a LEFT JOIN with the `store attributes` (on Store_ID), and a LEFT JOIN with `promotion details` (on Store_ID and Date). 
Grain:** Since the business needs to decide on a promotion *each month* per store, the final dataset grain must be **Store-Month** (one row = one specific store in one specific month).
Aggregations:** I would aggregate daily data to the monthly level: `total_items_sold` (SUM), `average_daily_footfall` (MEAN), `count_of_festival_days` (SUM), and `promotion_type` (MODE/Categorical).

### (b) EDA Strategy
1.Histogram of `items_sold`:** To check the distribution of the target variable. If heavily right-skewed, it would influence me to apply a log transformation before modeling.
2.Bar Chart of `items_sold` grouped by `promotion_type`:** To establish a baseline understanding of which promotion generally performs best historically.
3.Heatmap/Pivot Table of `items_sold` by `location_type` AND `promotion_type`:** To look for interaction effects. If Rural stores strongly prefer BOGO while Urban stores prefer Loyalty Points, I will explicitly create interaction features (e.g., `location_x_promo`) for the model.
4.Time-Series Line Chart of `items_sold` over 12 months:** To detect seasonality. If sales predictably spike in November/December, it validates the need for temporal features like `is_festival` or `month`.

### (c) Handling Promotion Imbalance
The 80% "no-promotion" baseline creates a heavy imbalance; the model will become overly optimized at predicting standard daily sales rather than promotional uplift. To address this, I would:
Sample Weighting:** Apply higher sample weights to the 20% of rows where a promotion *was* active during the model training phase, forcing the algorithm to penalize errors heavily on promotional days.
Uplift Modeling / Stratification:** Alternatively, isolate the promotional data to understand the delta (uplift) or down-sample the majority class (no-promo days) to create a more balanced training set.

---

## B3. Model Evaluation and Deployment

### (a) Train-Test Split and Metrics
Split Strategy:** I would use a **Temporal (Chronological) Split**. I would train the model on the first 30 months of data and test it on the final 6 months. 
Why Random is Inappropriate:** A random split causes data leakage. It allows the model to peek at future data points to predict past events, which is impossible in reality and results in falsely high accuracy.
Metrics:** * **MAE (Mean Absolute Error):** Easy to interpret for the business (e.g., "Our model is off by an average of 50 items per month").
    RMSE (Root Mean Squared Error):** Penalizes large errors heavily. This is critical for retail; predicting 500 items too few results in massive stockouts, so we want to heavily penalize wild inaccuracies.

### (b) Explaining Feature Importance for Different Recommendations
To explain why the model changes its mind for Store 12 between December and March, I would use **SHAP (SHapley Additive exPlanations) values** to generate local, prediction-level explanations.
For **December**, a SHAP waterfall chart might reveal that the temporal feature `is_festival = 1` or `month = 12` has a massive positive interaction with `Loyalty Points Bonus`, pushing that specific prediction up.
For **March**, the chart might show that the absence of festivals combined with standard `monthly_footfall` makes `Flat Discount` the strongest driver of volume. I would communicate this to marketing visually, showing how specific seasonal contexts override static store attributes.

### (c) End-to-End Deployment Process
1.Saving:** Once trained, the entire pipeline (preprocessors + model) is serialized and saved as an artifact using `joblib` or `pickle`.
2.Monthly Inference Pipeline:** A scheduled script (e.g., via Airflow or a simple Cron job) runs on the 25th of every month. It pulls the upcoming month's calendar data and current store attributes, passes them through the saved preprocessing pipeline, and predicts the `items_sold` for all 5 possible promotions for each of the 50 stores. A script then selects the `promotion_type` yielding the highest predicted volume and outputs a final dashboard/table for the marketing team.
3.Monitoring & Retraining:** I would monitor **Concept Drift** by tracking the model's MAE/RMSE month-over-month as actual sales data comes in. If the error exceeds an acceptable business threshold (e.g., >10% error), or if a major external shock occurs (like a new competitor opening), it triggers an automated retraining pipeline on the freshest data.