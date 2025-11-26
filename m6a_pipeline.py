#!/usr/bin/env python
# coding: utf-8

# In[24]:


import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

@dataclass
class Config:
    """
    Container for all configurable parameters (paths, thresholds, seeds).
    """
    xlsx_path: str = "Data/GSE104867_m6Apeaklist_with_readcounts.xlsx"
    csv_path:  str = "Data/ko_m6Apeaklist_with_readcounts.csv"
    ko_sheet_name: str = "KO m6A peak"
    delta_threshold: float = 0.75      # label threshold
    test_size: float = 0.30            # test split proportion
    random_state: int = 42             # seed for reproducibility

cfg = Config()

# fix NumPy random seed so all random operations are reproducible
np.random.seed(cfg.random_state)


# In[25]:


def ensure_csv_from_excel(cfg: Config) -> str:
    if os.path.exists(cfg.csv_path):
        return cfg.csv_path

    if not os.path.exists(cfg.xlsx_path):
        raise FileNotFoundError(f"Excel file not found: {cfg.xlsx_path}")
    ko_sheet = pd.read_excel(cfg.xlsx_path, sheet_name=cfg.ko_sheet_name)
    os.makedirs(os.path.dirname(cfg.csv_path), exist_ok=True)
    ko_sheet.to_csv(cfg.csv_path, index=False)
    return cfg.csv_path


def load_and_clean_raw_table(cfg: Config) -> pd.DataFrame:
    csv_path = ensure_csv_from_excel(cfg)
    df = pd.read_csv(csv_path)

    # Set appropriate dtypes for ID and categorical features
    df["GeneID"] = df["GeneID"].astype("Int64")
    df["location"] = df["location"].astype("category")
    df["strand"] = df["strand"].astype("category")
    df["overlap comparing to HyproN"] = df["overlap comparing to HyproN"].astype("category")

    # Compute peak length and drop invalid peaks
    df["peak_length"] = df["end"] - df["start"] + 1
    df = df[df["peak_length"] > 0].reset_index(drop=True)

    # Identify input/IP read-count columns by name pattern
    input_cols = [c for c in df.columns if "read count perl window in input sample" in c]
    ip_cols    = [c for c in df.columns if "read count perl window in IP sample" in c]
    # Compute mean read counts across windows for input and IP
    df["mean_input_count"] = df[input_cols].mean(axis=1)
    df["mean_ip_count"]    = df[ip_cols].mean(axis=1)

    return df


# In[26]:


def quantile_normalize(df_values: pd.DataFrame) -> pd.DataFrame:
    # Sort each column independently (ascending) to get rank-wise values
    sorted_df = pd.DataFrame(
        np.sort(df_values.values, axis=0),
        index=df_values.index,
        columns=df_values.columns,
    )
    rank_means = sorted_df.mean(axis=1)
    # Compute integer ranks (starting from 0 after subtracting 1)
    ranks = df_values.rank(method="min").astype(int) - 1

    # Replace each value by the mean value of its rank across columns
    normalized = df_values.copy()
    for col in df_values.columns:
        normalized[col] = ranks[col].map(rank_means).values
    return normalized

def stabilise_within_peak_variance(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, float]:
    # Select WT log2 enrichment replicate columns
    wt_cols = ["log2(WT.R1.enrichment)", "log2(WT.R2.enrichment)", "log2(WT.R3.enrichment)"]
    wt_raw = df[wt_cols].copy()

    # Row-wise variance across WT replicates (per peak)
    raw_var = wt_raw.var(axis=1, ddof=1)

    # Quantile-normalise the WT replicate columns
    wt_qn = quantile_normalize(wt_raw)
    lower = wt_qn.quantile(0.01)
    upper = wt_qn.quantile(0.99)
    # Clip extreme values to [1%, 99%] per column
    wt_stab = wt_qn.clip(lower=lower, upper=upper, axis=1)
    # Row-wise variance after stabilisation
    stab_var = wt_stab.var(axis=1, ddof=1)

    # Compute mean variance and relative reduction 
    mean_raw = raw_var.mean()
    mean_stab = stab_var.mean()
    reduction_pct = (1.0 - mean_stab / mean_raw) * 100.0

    print("Within-peak variance (WT log2 enrichment):")
    print(f"  Mean raw variance       : {mean_raw:.4f}")
    print(f"  Mean stabilised variance: {mean_stab:.4f}")
    print(f"  Relative reduction      : {reduction_pct:.1f}%")

    plt.figure()
    plt.hist(raw_var,  bins=50, alpha=0.6, label="Raw variance")
    plt.hist(stab_var, bins=50, alpha=0.6, label="Stabilised variance")
    plt.xlabel("Within-peak variance across WT replicates")
    plt.ylabel("Number of peaks")
    plt.title("Effect of stabilisation on within-peak variance")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return raw_var, stab_var, reduction_pct


# In[27]:


def make_imbalanced_labels(df: pd.DataFrame, cfg: Config) -> pd.Series:
    # Define WT and KO log2 enrichment replicate columns
    wt_cols = ["log2(WT.R1.enrichment)", "log2(WT.R2.enrichment)", "log2(WT.R3.enrichment)"]
    ko_cols = ["log2(KO.R1.enrichment)", "log2(KO.R2.enrichment)", "log2(KO.R3.enrichment)"]

    # Work on a copy to avoid modifying the original DataFrame
    df = df.copy()
    # Average WT and KO log2 enrichment across replicates
    df["mean_WT"] = df[wt_cols].mean(axis=1)
    df["mean_KO"] = df[ko_cols].mean(axis=1)
    # Compute KO–WT difference in mean log2 enrichment
    df["delta_KO_minus_WT"] = df["mean_KO"] - df["mean_WT"]

    # Label peaks as positive if KO–WT delta exceeds the chosen threshold
    labels = (df["delta_KO_minus_WT"] > cfg.delta_threshold).astype(int)

    print("Imbalanced label stats (KO hyper-methylated peaks):")
    print(labels.value_counts())
    print(f"Positive rate: {labels.mean():.3%}")
    return labels


def build_modelling_table(df: pd.DataFrame, labels: pd.Series):
    numeric_features = ["start", "end", "peak_length", "mean_input_count", "mean_ip_count"]

    # Add all raw read-count related columns as numeric features
    for c in df.columns:
        if c.startswith("read count perl window in input sample") or c.startswith(
            "median read count of input sample in all100nt windows"
        ) or c.startswith("read count perl window in IP sample") or c.startswith(
            "median read count of IP sample in all100nt windows"
        ):
            if c not in numeric_features:
                numeric_features.append(c)

    categorical_features = ["location", "overlap comparing to HyproN"]

    X = df[numeric_features + categorical_features].copy()
    y = labels
    return X, y, numeric_features, categorical_features


def train_baseline_and_weighted_models(
    X, y, numeric_features, categorical_features, cfg: Config
):
    # Stratified train/test split to preserve class imbalance structure
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y,
    )

    # Preprocessing: scale numeric features, one-hot encode categorical features
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    # Helper to fit a logistic regression model with a given class_weight setting
    def fit_model(class_weight):
        model = LogisticRegression(
            max_iter=1000, class_weight=class_weight, solver="lbfgs"
        )
        # Full pipeline: preprocessing + logistic regression
        pipe = Pipeline([("preprocess", preprocess),
                         ("model",      model)])
        # Fit on training data
        pipe.fit(X_train, y_train)
        # Predict positive-class probabilities on the test set
        proba = pipe.predict_proba(X_test)[:, 1]
         # Compute precision–recall AUC and full PR curve
        pr_auc = average_precision_score(y_test, proba)
        precision, recall, _ = precision_recall_curve(y_test, proba)
        return pipe, pr_auc, precision, recall

    baseline_model, pr_auc_base, prec_base, rec_base = fit_model(class_weight=None)
    # Weighted model: class-balanced logistic regression
    weighted_model, pr_auc_weighted, prec_weighted, rec_weighted = fit_model(
        class_weight="balanced"
    )

    # Relative improvement in PR-AUC (percentage)
    improvement_pct = (pr_auc_weighted - pr_auc_base) / pr_auc_base * 100.0

    print("Precision–Recall AUC on rare KO-hyper peaks:")
    print(f"  Baseline   (unweighted) PR-AUC: {pr_auc_base:.3f}")
    print(f"  Weighted (class-balanced) PR-AUC: {pr_auc_weighted:.3f}")
    print(f"  Relative improvement: {improvement_pct:.1f}%")

    plt.figure()
    plt.step(rec_base,      prec_base,      where="post",
             label=f"Baseline (AP={pr_auc_base:.3f})")
    plt.step(rec_weighted,  prec_weighted,  where="post",
             label=f"Weighted (AP={pr_auc_weighted:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall curves for rare KO-hyper peaks")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return pr_auc_base, pr_auc_weighted, improvement_pct


# In[28]:


df = load_and_clean_raw_table(cfg)

# Step 1: stabilise within-peak variance across WT replicates
_, _, reduction_pct = stabilise_within_peak_variance(df)

# Step 2: build an imbalanced binary label for KO-hyper peaks
labels = make_imbalanced_labels(df, cfg)

# Step 3: construct feature matrix X and label vector y
X, y, num_feats, cat_feats = build_modelling_table(df, labels)
# Step 4: train baseline vs class-weighted logistic regression models
pr_base, pr_weighted, imp_pct = train_baseline_and_weighted_models(
    X, y, num_feats, cat_feats, cfg
)

print("\nSummary:")
print(f"* Mean within-peak variance reduced by {reduction_pct:.1f}%.")
print(f"* PR-AUC improved from {pr_base:.3f} to {pr_weighted:.3f} "
      f"({imp_pct:.1f}% relative gain).")

