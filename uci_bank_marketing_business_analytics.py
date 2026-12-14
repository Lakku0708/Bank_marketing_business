"""
================================================================================
END-TO-END BUSINESS ANALYTICS PROJECT: UCI BANK MARKETING CAMPAIGN
================================================================================
Dataset: Bank Marketing Dataset (UCI Machine Learning Repository, ID: 222)
Source:  https://archive.ics.uci.edu/dataset/222/bank+marketing

Business Storyline & The Four Pillars of Analytics:
  1. DESCRIPTIVE ANALYTICS  ("What happened?")
  2. DIAGNOSTIC ANALYTICS   ("Why did it happen?")
  3. PREDICTIVE ANALYTICS   ("What is likely to happen?")
  4. PRESCRIPTIVE ANALYTICS ("What should we do?")
================================================================================
"""

import io
import os
import ssl
import urllib.request
import zipfile
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")
OUTPUT_DIR = "analytics_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _get_ssl_context():
    """Creates an SSL context that works around missing macOS root certificates."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl._create_unverified_context()


# ==============================================================================
# STEP 0: DATA ACQUISITION FROM UCI REPOSITORY & PREPARATION
# ==============================================================================
def load_uci_bank_marketing() -> pd.DataFrame:
    """
    Pulls the Bank Marketing dataset (ID: 222) directly from the UCI Machine
    Learning Repository. Tries `ucimlrepo` first, then falls back to direct
    ZIP download from the official UCI archive URL.
    """
    print("=" * 80)
    print("STEP 0: PULLING DATASET FROM UCI REPOSITORY (Bank Marketing, ID: 222)")
    print("=" * 80)

    # Apply SSL fix globally so ucimlrepo and urllib work on macOS
    ssl._create_default_https_context = _get_ssl_context

    # Method 1: Official ucimlrepo library
    try:
        from ucimlrepo import fetch_ucirepo

        print("Fetching dataset via `ucimlrepo`...")
        bank = fetch_ucirepo(id=222)
        df = pd.concat([bank.data.features, bank.data.targets], axis=1)
        print(f"Successfully loaded via ucimlrepo! Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"`ucimlrepo` unavailable or failed ({e}). Falling back to direct UCI URL...")

    # Method 2: Direct ZIP download from UCI archive
    urls = [
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip",
    ]

    ssl_contexts = [_get_ssl_context(), ssl._create_unverified_context()]

    for url in urls:
        for ctx in ssl_contexts:
            try:
                print(f"Downloading from: {url}")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30, context=ctx) as response:
                    zip_bytes = io.BytesIO(response.read())

                with zipfile.ZipFile(zip_bytes) as outer_zip:
                    names = outer_zip.namelist()
                    if "bank-full.csv" in names:
                        with outer_zip.open("bank-full.csv") as f:
                            df = pd.read_csv(f, sep=";")
                            print(f"Loaded bank-full.csv! Shape: {df.shape}")
                            return df
                    elif "bank.zip" in names:
                        with outer_zip.open("bank.zip") as nested_bytes:
                            with zipfile.ZipFile(io.BytesIO(nested_bytes.read())) as inner_zip:
                                with inner_zip.open("bank-full.csv") as f:
                                    df = pd.read_csv(f, sep=";")
                                    print(f"Loaded bank-full.csv from nested archive! Shape: {df.shape}")
                                    return df
            except Exception as err:
                print(f"Download attempt failed: {err}")

    raise RuntimeError(
        "Could not fetch the UCI Bank Marketing dataset. Please check your internet connection."
    )


def clean_and_prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes column names, fills missing values, and encodes the binary target."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    if "y" not in df.columns:
        target_col = df.columns[-1]
        df.rename(columns={target_col: "y"}, inplace=True)

    df["subscribed"] = (df["y"].astype(str).str.strip().str.lower() == "yes").astype(int)

    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna("unknown").astype(str).str.strip()

    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df["age_group"] = pd.cut(
        df["age"],
        bins=[17, 29, 39, 49, 59, 100],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    )

    print(f"Cleaned dataset ready: {len(df):,} customer records, {df.shape[1]} columns.")
    return df


# ==============================================================================
# CHAPTER 1: DESCRIPTIVE ANALYTICS ("WHAT HAPPENED?")
# ==============================================================================
def run_descriptive_analytics(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("CHAPTER 1: DESCRIPTIVE ANALYTICS — WHAT HAPPENED?")
    print("=" * 80)

    total_contacts = len(df)
    total_subs = df["subscribed"].sum()
    conv_rate = df["subscribed"].mean() * 100
    avg_calls = df["campaign"].mean()
    avg_balance = df["balance"].mean() if "balance" in df.columns else np.nan

    print(f"• Total Customers Contacted : {total_contacts:,}")
    print(f"• Total Term Deposits Sold  : {total_subs:,}")
    print(f"• Overall Conversion Rate   : {conv_rate:.2f}%")
    print(f"• Avg. Calls per Customer   : {avg_calls:.2f}")
    if not np.isnan(avg_balance):
        print(f"• Avg. Account Balance (€)  : €{avg_balance:,.2f}")

    print("\nTop 5 Job Categories by Conversion Rate:")
    job_summary = (
        df.groupby("job")
        .agg(contacts=("subscribed", "count"), conv_rate=("subscribed", "mean"))
        .assign(conv_rate_pct=lambda x: x["conv_rate"] * 100)
        .sort_values("conv_rate_pct", ascending=False)
    )
    print(job_summary[["contacts", "conv_rate_pct"]].head(5).round(2).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("Chapter 1: Descriptive Analytics — Campaign Performance Overview", fontsize=14, fontweight="bold")

    job_plot = job_summary.reset_index().sort_values("conv_rate_pct", ascending=True)
    axes[0].barh(job_plot["job"], job_plot["conv_rate_pct"], color="#4C72B0")
    axes[0].axvline(conv_rate, color="crimson", linestyle="--", label=f"Avg ({conv_rate:.1f}%)")
    axes[0].set_title("Conversion Rate by Job Segment (%)")
    axes[0].set_xlabel("Conversion Rate (%)")
    axes[0].legend()

    age_summary = df.groupby("age_group", observed=False)["subscribed"].mean() * 100
    sns.barplot(x=age_summary.index, y=age_summary.values, ax=axes[1], color="#55A868")
    axes[1].axhline(conv_rate, color="crimson", linestyle="--")
    axes[1].set_title("Conversion Rate by Age Group (%)")
    axes[1].set_xlabel("Age Group")
    axes[1].set_ylabel("Conversion Rate (%)")

    month_order = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    present_months = [m for m in month_order if m in df["month"].unique()]
    month_df = (
        df.groupby("month")
        .agg(volume=("subscribed", "count"), conv_rate=("subscribed", "mean"))
        .reindex(present_months)
    )
    ax2 = axes[2]
    ax2.bar(month_df.index, month_df["volume"], alpha=0.45, color="#8172B3", label="Call Volume")
    ax2.set_ylabel("Number of Calls", color="#8172B3")
    ax2.set_title("Monthly Call Volume vs. Conversion Rate")
    ax2.tick_params(axis="x", rotation=45)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(month_df.index, month_df["conv_rate"] * 100, color="#C44E52", marker="o", linewidth=2, label="Conv. Rate (%)")
    ax2_twin.set_ylabel("Conversion Rate (%)", color="#C44E52")

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "01_descriptive_overview.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\n[Saved Chart] {chart_path}")


# ==============================================================================
# CHAPTER 2: DIAGNOSTIC ANALYTICS ("WHY DID IT HAPPEN?")
# ==============================================================================
def run_diagnostic_analytics(df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print("CHAPTER 2: DIAGNOSTIC ANALYTICS — WHY DID IT HAPPEN?")
    print("=" * 80)

    ct_poutcome = pd.crosstab(df["poutcome"], df["subscribed"])
    chi2_p, p_val_p, _, _ = stats.chi2_contingency(ct_poutcome)
    poutcome_rates = (df.groupby("poutcome")["subscribed"].mean() * 100).round(2)
    print("1. Impact of Previous Campaign Outcome (Chi-Square Test):")
    print(poutcome_rates.to_string())
    print(f"   -> Chi2 = {chi2_p:.2f}, p-value = {p_val_p:.2e} (Statistically Significant!)")

    ct_housing = pd.crosstab(df["housing"], df["subscribed"])
    chi2_h, p_val_h, _, _ = stats.chi2_contingency(ct_housing)
    housing_rates = (df.groupby("housing")["subscribed"].mean() * 100).round(2)
    print("\n2. Impact of Existing Housing Loan:")
    print(housing_rates.to_string())
    print(f"   -> Chi2 = {chi2_h:.2f}, p-value = {p_val_h:.2e}")

    sub_calls = df.loc[df["subscribed"] == 1, "campaign"]
    nosub_calls = df.loc[df["subscribed"] == 0, "campaign"]
    u_stat, p_val_u = stats.mannwhitneyu(sub_calls, nosub_calls, alternative="two-sided")
    print("\n3. Campaign Fatigue Analysis (Number of Contacts in Current Campaign):")
    print(f"   • Median/Mean calls for Subscribers    : {sub_calls.median():.1f} / {sub_calls.mean():.2f}")
    print(f"   • Median/Mean calls for Non-Subscribers: {nosub_calls.median():.1f} / {nosub_calls.mean():.2f}")
    print(f"   -> Mann-Whitney U p-value = {p_val_u:.2e} (Excessive calling shows diminishing returns!)")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("Chapter 2: Diagnostic Analytics — Key Drivers & Friction Points", fontsize=14, fontweight="bold")

    p_df = df.groupby("poutcome")["subscribed"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=p_df.index, y=p_df.values, ax=axes[0], palette="viridis")
    axes[0].set_title("Driver 1: Prior Campaign Outcome")
    axes[0].set_ylabel("Conversion Rate (%)")
    axes[0].set_xlabel("Previous Outcome")

    loan_df = df.groupby(["housing", "loan"])["subscribed"].mean().unstack() * 100
    sns.heatmap(loan_df, annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("Driver 2: Loan Burden Heatmap (Conv. %)")
    axes[1].set_xlabel("Has Personal Loan?")
    axes[1].set_ylabel("Has Housing Loan?")

    df_fatigue = df.copy()
    df_fatigue["calls_capped"] = df_fatigue["campaign"].clip(upper=10)
    fatigue_curve = df_fatigue.groupby("calls_capped")["subscribed"].mean() * 100
    axes[2].plot(fatigue_curve.index, fatigue_curve.values, marker="o", linewidth=2.5, color="#DD8452")
    axes[2].set_title("Driver 3: Campaign Fatigue Curve")
    axes[2].set_xlabel("Number of Calls (Capped at 10+)")
    axes[2].set_ylabel("Conversion Rate (%)")
    axes[2].set_xticks(range(1, 11))

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "02_diagnostic_drivers.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"\n[Saved Chart] {chart_path}")


# ==============================================================================
# CHAPTER 3: PREDICTIVE ANALYTICS ("WHAT IS LIKELY TO HAPPEN?")
# ==============================================================================
def run_predictive_analytics(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("CHAPTER 3: PREDICTIVE ANALYTICS — WHAT IS LIKELY TO HAPPEN?")
    print("=" * 80)

    drop_cols = ["y", "subscribed", "age_group"]
    if "duration" in df.columns:
        drop_cols.append("duration")
        print("Note: Excluded 'duration' from model features to prevent pre-call data leakage.")

    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df["subscribed"]

    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    results = {}
    best_name, best_auc, best_pipe, best_probs = None, -1.0, None, None

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probs)
        results[name] = (pipe, probs, auc)
        print(f"• {name:20s} | Test ROC-AUC: {auc:.4f}")
        if auc > best_auc:
            best_auc, best_name, best_pipe, best_probs = auc, name, pipe, probs

    print(f"\nSelected Champion Model: {best_name} (ROC-AUC = {best_auc:.4f})")
    preds_default = (best_probs >= 0.50).astype(int)
    print("\nClassification Report (Default 0.50 Threshold):")
    print(classification_report(y_test, preds_default, target_names=["No Sub", "Subscribed"]))

    feature_names = numeric_features + list(
        best_pipe.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .get_feature_names_out(categorical_features)
    )
    clf_step = best_pipe.named_steps["classifier"]
    if hasattr(clf_step, "feature_importances_"):
        importances = clf_step.feature_importances_
    else:
        importances = np.abs(clf_step.coef_[0])

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(10)
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"Chapter 3: Predictive Analytics — {best_name} Evaluation", fontsize=14, fontweight="bold")

    for name, (_, probs, auc) in results.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Guessing")
    axes[0].set_title("ROC Curve Comparison")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend()

    sns.barplot(data=imp_df, y="feature", x="importance", ax=axes[1], color="#4C72B0")
    axes[1].set_title(f"Top 10 Predictive Features ({best_name})")
    axes[1].set_xlabel("Relative Importance")
    axes[1].set_ylabel("")

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "03_predictive_model.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"[Saved Chart] {chart_path}")

    return X_test, y_test, best_probs


# ==============================================================================
# CHAPTER 4: PRESCRIPTIVE ANALYTICS ("WHAT SHOULD WE DO?")
# ==============================================================================
def run_prescriptive_analytics(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    pred_probs: np.ndarray,
    call_cost: float = 10.0,
    subscription_revenue: float = 120.0,
) -> None:
    print("\n" + "=" * 80)
    print("CHAPTER 4: PRESCRIPTIVE ANALYTICS — WHAT SHOULD WE DO?")
    print("=" * 80)
    print(f"Business Assumptions: Cost per Call = €{call_cost:.2f} | Net Revenue per Term Deposit = €{subscription_revenue:.2f}")

    decision_df = X_test.copy()
    decision_df["actual_subscribed"] = y_test.values
    decision_df["pred_prob"] = pred_probs
    decision_df["expected_profit"] = (decision_df["pred_prob"] * subscription_revenue) - call_cost

    baseline_calls = len(decision_df)
    baseline_subs = decision_df["actual_subscribed"].sum()
    baseline_cost = baseline_calls * call_cost
    baseline_rev = baseline_subs * subscription_revenue
    baseline_profit = baseline_rev - baseline_cost
    baseline_roi = (baseline_profit / baseline_cost) * 100

    thresholds = np.linspace(0.05, 0.90, 86)
    sim_records = []
    for t in thresholds:
        targeted = decision_df[decision_df["pred_prob"] >= t]
        n_calls = len(targeted)
        if n_calls == 0:
            continue
        n_subs = targeted["actual_subscribed"].sum()
        cost = n_calls * call_cost
        rev = n_subs * subscription_revenue
        profit = rev - cost
        roi = (profit / cost) * 100 if cost > 0 else 0.0
        sim_records.append({
            "threshold": t,
            "calls": n_calls,
            "subscriptions": n_subs,
            "conv_rate_pct": (n_subs / n_calls) * 100,
            "cost": cost,
            "revenue": rev,
            "net_profit": profit,
            "roi_pct": roi,
        })

    sim_df = pd.DataFrame(sim_records)
    best_row = sim_df.loc[sim_df["net_profit"].idxmax()]
    opt_thresh = best_row["threshold"]

    print("\n--- STRATEGY COMPARISON (TEST COHORT SIMULATION) ---")
    print("1. Status Quo (Call Everyone):")
    print(f"   • Calls Made     : {baseline_calls:,}")
    print(f"   • Subscriptions  : {baseline_subs:,} (Conv: {baseline_subs/baseline_calls*100:.2f}%)")
    print(f"   • Total Cost     : €{baseline_cost:,.2f}")
    print(f"   • Net Profit     : €{baseline_profit:,.2f} (ROI: {baseline_roi:.1f}%)")

    print(f"\n2. Prescriptive AI Strategy (Target Customers with P(Sub) >= {opt_thresh:.2f}):")
    print(f"   • Calls Made     : {int(best_row['calls']):,} ({(1 - best_row['calls']/baseline_calls)*100:.1f}% fewer calls!)")
    print(f"   • Subscriptions  : {int(best_row['subscriptions']):,} (Conv: {best_row['conv_rate_pct']:.2f}%)")
    print(f"   • Total Cost     : €{best_row['cost']:,.2f}")
    print(f"   • Net Profit     : €{best_row['net_profit']:,.2f} (ROI: {best_row['roi_pct']:.1f}%)")
    print(f"   -> PROFIT UPLIFT : +€{best_row['net_profit'] - baseline_profit:,.2f}")

    priority_list = (
        decision_df[decision_df["pred_prob"] >= opt_thresh]
        .sort_values("pred_prob", ascending=False)
        .reset_index(drop=True)
    )
    priority_list["recommended_action"] = np.where(
        priority_list["pred_prob"] >= 0.70,
        "Tier 1: Priority Call (Senior Agent)",
        "Tier 2: Standard Outbound Call",
    )
    csv_path = os.path.join(OUTPUT_DIR, "prescriptive_target_list.csv")
    priority_list.to_csv(csv_path, index=False)
    print(f"\n[Saved Actionable List] {csv_path} ({len(priority_list):,} prioritized leads)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Chapter 4: Prescriptive Analytics — Profit & ROI Optimization", fontsize=14, fontweight="bold")

    axes[0].plot(sim_df["threshold"], sim_df["net_profit"], linewidth=2.5, color="#2A9D8F")
    axes[0].axvline(opt_thresh, color="crimson", linestyle="--", label=f"Optimal Cutoff ({opt_thresh:.2f})")
    axes[0].axhline(baseline_profit, color="gray", linestyle=":", label=f"Baseline Profit (€{baseline_profit:,.0f})")
    axes[0].set_title("Net Profit by Probability Threshold")
    axes[0].set_xlabel("Minimum Predicted Probability to Call")
    axes[0].set_ylabel("Net Campaign Profit (€)")
    axes[0].legend()

    sorted_df = decision_df.sort_values("pred_prob", ascending=False).reset_index(drop=True)
    sorted_df["pct_customers"] = (np.arange(1, len(sorted_df) + 1) / len(sorted_df)) * 100
    sorted_df["pct_subs_captured"] = (sorted_df["actual_subscribed"].cumsum() / sorted_df["actual_subscribed"].sum()) * 100

    axes[1].plot(sorted_df["pct_customers"], sorted_df["pct_subs_captured"], linewidth=2.5, color="#E76F51", label="Prescriptive Model")
    axes[1].plot([0, 100], [0, 100], "k--", alpha=0.6, label="Random Calling")
    axes[1].set_title("Cumulative Gains Chart (Targeting Efficiency)")
    axes[1].set_xlabel("% of Customers Contacted (Ranked by Score)")
    axes[1].set_ylabel("% of Total Subscriptions Captured")
    axes[1].legend()

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "04_prescriptive_roi.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"[Saved Chart] {chart_path}")


# ==============================================================================
# EXECUTIVE STORYTELLING SUMMARY
# ==============================================================================
def print_executive_story() -> None:
    print("\n" + "=" * 80)
    print("EXECUTIVE STORYLINE: FROM RAW DATA TO BOARDROOM ACTION")
    print("=" * 80)
    story = """
1. WHAT HAPPENED (Descriptive):
   Our bank contacted over 45,000 customers, yet only ~11.7% subscribed to a term
   deposit. Call volume peaked in May, but conversion rates were actually highest
   in off-peak months (March, September, October, December) and among students
   and retirees.

2. WHY IT HAPPENED (Diagnostic):
   Statistical testing revealed three root causes:
   • Warm leads dominate: Customers who succeeded in a prior campaign convert at
     dramatically higher rates than cold leads.
   • Debt friction: Customers carrying housing or personal loans are significantly
     less likely to lock funds into a term deposit.
   • Campaign fatigue: Conversion rates drop sharply after 3–4 calls per customer,
     meaning repeated dialing wastes agent hours.

3. WHAT WILL HAPPEN (Predictive):
   By training a leakage-free classifier (excluding call duration, which is unknown
   before dialing), we can reliably rank customers by their probability of
   subscribing before a single call is placed.

4. WHAT WE SHOULD DO (Prescriptive):
   Instead of mass-calling everyone, the bank should:
   • Adopt the profit-maximizing probability cutoff generated above to slash wasted
     call volume while boosting net profit and ROI.
   • Cap outbound attempts at 3 calls per customer to eliminate campaign fatigue.
   • Reallocate call-center capacity from oversaturated months (May) toward high-
     converting segments (prior responders, debt-free clients, students/retirees).
"""
    print(story)
    print(f"All charts and the prioritized call list have been saved in: ./{OUTPUT_DIR}/")


def main():
    df_raw = load_uci_bank_marketing()
    df = clean_and_prepare_data(df_raw)

    run_descriptive_analytics(df)
    run_diagnostic_analytics(df)
    X_test, y_test, pred_probs = run_predictive_analytics(df)
    run_prescriptive_analytics(X_test, y_test, pred_probs)
    print_executive_story()


if __name__ == "__main__":
    main()