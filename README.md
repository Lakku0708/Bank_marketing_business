# Bank Marketing Business Analytics

An end-to-end business analytics project applying all four pillars of analytics—**Descriptive, Diagnostic, Predictive, and Prescriptive**—to the **UCI Bank Marketing Dataset (ID: 222)**. The pipeline automates data ingestion, statistical hypothesis testing, leakage-free machine learning, and profit-maximizing campaign simulation.

---

## Business Objective
Outbound telemarketing campaigns incur high operational costs while yielding low average conversion rates (~11.7%). This project builds a complete analytical workflow to:
1. **Describe** historical campaign performance across customer segments and calendar months.
2. **Diagnose** statistically significant drivers of subscription and campaign fatigue.
3. **Predict** each customer's probability of subscribing to a term deposit *before* dialing.
4. **Prescribe** a profit-maximizing probability cutoff and tiered outbound call list.

---

## Dataset
* **Source:** [UCI Machine Learning Repository — Bank Marketing (ID: 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing)
* **Records:** 45,211 customer interactions (`bank-full.csv`)
* **Target:** `y` (`yes` / `no` term deposit subscription), encoded as `subscribed` (`1` / `0`)
* **Ingestion:** Automatically fetched via `ucimlrepo` with a direct HTTPS ZIP fallback and SSL handling.

### Key Features
* **Demographics:** `age` (binned into `age_group`), `job`, `marital`, `education`
* **Financial Profile:** `balance`, `default`, `housing`, `loan`
* **Current Campaign:** `contact`, `day`, `month`, `campaign`
* **Historical Context:** `pdays`, `previous`, `poutcome`
* **Leakage Prevention:** `duration` (call length) is excluded from predictive modeling because it is unknown prior to placing a call.

---

## Analytics Workflow

### 1. Descriptive Analytics — *What happened?*
* Calculates campaign KPIs: total contacts, total subscriptions, overall conversion rate, average calls per customer, and average account balance.
* Visualizes conversion rates by **job category**, **age group**, and **monthly call volume vs. conversion rate**.
* **Output:** `analytics_outputs/01_descriptive_overview.png`

### 2. Diagnostic Analytics — *Why did it happen?*
* **Prior Campaign Outcome (Chi-Square Test):** Measures conversion lift among warm leads from previous campaigns.
* **Loan Burden Friction (Chi-Square Test + Heatmap):** Evaluates how housing and personal loans impact subscription rates.
* **Campaign Fatigue (Mann-Whitney U Test):** Quantifies diminishing returns as call frequency increases (1 to 10+ calls).
* **Output:** `analytics_outputs/02_diagnostic_drivers.png`

### 3. Predictive Analytics — *What is likely to happen?*
* Uses a stratified 75/25 train-test split and a `scikit-learn` pipeline (`StandardScaler` + `OneHotEncoder`).
* Trains and compares **Logistic Regression** and **Random Forest** classifiers, selecting the champion model by **Test ROC-AUC**.
* Outputs a classification report, ROC curve comparison, and the **Top 10 Predictive Features**.
* **Output:** `analytics_outputs/03_predictive_model.png`

### 4. Prescriptive Analytics — *What should we do?*
* Simulates campaign net profit and ROI across probability thresholds (`0.05` to `0.90`) using configurable unit economics (default: **€10/call cost**, **€120 net revenue/subscription**):
  `Expected Profit = (Predicted Probability × Subscription Revenue) - Call Cost`
* Benchmarks the optimal threshold against the status quo ("call everyone") and exports a prioritized call list:
  * **Tier 1: Priority Call (Senior Agent)** — `pred_prob >= 0.70`
  * **Tier 2: Standard Outbound Call** — `optimal_threshold <= pred_prob < 0.70`
* **Outputs:** `analytics_outputs/04_prescriptive_roi.png` and `analytics_outputs/prescriptive_target_list.csv`

---

## Key Recommendations
* **Switch to Score-Based Targeting:** Only dial customers above the profit-maximizing probability cutoff to reduce wasted calls and increase net profit.
* **Cap Outbound Attempts:** Limit calls to ~3 per customer per campaign to avoid campaign fatigue.
* **Reallocate Capacity:** Shift agent hours away from oversaturated months (May) toward high-converting off-peak months and debt-free or previously responsive segments.

---

## How to Run

### 1. Clone the Repository
```bash
git clone [https://github.com/Lakku0708/Bank_marketing_business.git](https://github.com/Lakku0708/Bank_marketing_business.git)
cd Bank_marketing_business
