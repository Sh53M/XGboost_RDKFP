
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import (
    mannwhitneyu,
    ks_2samp,
    ttest_ind
)

# ============================================================
# 1. PATHS
# ============================================================

BASE = "/mnt/dados/PROJECT_TRAINING/sheida"

PIC50_PATH = os.path.join(
    BASE,
    "pIC50_values.csv"
)

AUDIT_DIR = os.path.join(
    BASE,
    "SCAFFOLD_VALIDATION",
    "XGBOOST_KS_SCAFFOLD_RESULTS"
)

OUTPUT_DIR = os.path.join(
    AUDIT_DIR,
    "PIC50_DISTRIBUTION_ANALYSIS"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD ORIGINAL pIC50 DATASET
# ============================================================

pic50_df = pd.read_csv(PIC50_PATH)

required_columns = {"id", "pIC50"}

assert required_columns.issubset(pic50_df.columns), (
    "pIC50_values.csv must contain columns: id and pIC50"
)

# Normalize IDs to strings to avoid integer/float mismatches.

def normalize_id(value):

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


pic50_df["id_normalized"] = pic50_df["id"].apply(normalize_id)

pic50_df["pIC50"] = pd.to_numeric(
    pic50_df["pIC50"],
    errors="coerce"
)

pic50_df = pic50_df.dropna(
    subset=["id_normalized", "pIC50"]
)

# Build ID -> pIC50 mapping.
# Check duplicate IDs before creating the dictionary.

duplicate_ids = pic50_df[
    pic50_df["id_normalized"].duplicated(keep=False)
]

if len(duplicate_ids) > 0:

    print("\nWARNING: Duplicate IDs detected in pIC50_values.csv")

    duplicate_counts = (
        duplicate_ids.groupby("id_normalized")["pIC50"]
        .nunique()
    )

    conflicting_ids = duplicate_counts[
        duplicate_counts > 1
    ]

    if len(conflicting_ids) > 0:

        raise ValueError(
            "Some IDs have conflicting pIC50 values. "
            "Resolve these before continuing."
        )

    pic50_df = pic50_df.drop_duplicates(
        subset="id_normalized"
    )

pic50_map = dict(
    zip(
        pic50_df["id_normalized"],
        pic50_df["pIC50"]
    )
)

print("\n===== ORIGINAL pIC50 DATASET =====")
print("Number of records:", len(pic50_df))
print("Unique IDs:", len(pic50_map))

# ============================================================
# 3. LOAD KS SCAFFOLD ASSIGNMENTS
# ============================================================

train_audit = pd.read_csv(
    os.path.join(
        AUDIT_DIR,
        "TRAIN_SCAFFOLD_KS.csv"
    )
)

test_audit = pd.read_csv(
    os.path.join(
        AUDIT_DIR,
        "TEST_SCAFFOLD_KS.csv"
    )
)

print("\n===== KS DATASET =====")
print("Training records:", len(train_audit))
print("Test records:", len(test_audit))

# ============================================================
# 4. MAP CANDIDATE IDs TO ORIGINAL pIC50 VALUES
# ============================================================

def resolve_pic50(candidate_ids):

    if pd.isna(candidate_ids):
        return np.nan, "MISSING_ID"

    ids = [
        normalize_id(x)
        for x in str(candidate_ids).split(";")
    ]

    ids = [x for x in ids if x is not None]

    if len(ids) == 0:
        return np.nan, "MISSING_ID"

    values = []

    for compound_id in ids:

        if compound_id not in pic50_map:
            return np.nan, "ID_NOT_FOUND"

        values.append(pic50_map[compound_id])

    unique_values = np.unique(
        np.round(values, decimals=8)
    )

    if len(unique_values) == 1:

        return float(unique_values[0]), "RESOLVED"

    return np.nan, "CONFLICTING_PIC50"


def map_dataset(df, dataset_name):

    df = df.copy()

    resolved = df["candidate_ids"].apply(
        resolve_pic50
    )

    df["pIC50_original"] = [
        x[0] for x in resolved
    ]

    df["pIC50_mapping_status"] = [
        x[1] for x in resolved
    ]

    df["dataset_partition"] = dataset_name

    return df


train_audit = map_dataset(
    train_audit,
    "TRAIN"
)

test_audit = map_dataset(
    test_audit,
    "TEST"
)

# ============================================================
# 5. MAPPING QUALITY CONTROL
# ============================================================

print("\n===== pIC50 MAPPING QUALITY =====")

print("\nTRAIN:")
print(
    train_audit["pIC50_mapping_status"].value_counts()
)

print("\nTEST:")
print(
    test_audit["pIC50_mapping_status"].value_counts()
)

# Save complete mapping audit.

mapping_audit = pd.concat(
    [train_audit, test_audit],
    ignore_index=True
)

mapping_audit.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "PIC50_ID_MAPPING_AUDIT.csv"
    ),
    index=False
)

# Keep only records with unambiguous pIC50 mappings.

train_valid = train_audit[
    train_audit["pIC50_mapping_status"] == "RESOLVED"
].copy()

test_valid = test_audit[
    test_audit["pIC50_mapping_status"] == "RESOLVED"
].copy()

train = train_valid["pIC50_original"].to_numpy()
test = test_valid["pIC50_original"].to_numpy()

assert len(train) > 0
assert len(test) > 0

print("\n===== FINAL ANALYSIS DATASET =====")
print("Training samples:", len(train))
print("Test samples:", len(test))

print(
    "Excluded training records:",
    len(train_audit) - len(train_valid)
)

print(
    "Excluded test records:",
    len(test_audit) - len(test_valid)
)

# ============================================================
# 6. DESCRIPTIVE STATISTICS
# ============================================================

def calculate_statistics(values):

    return {
        "N": len(values),
        "Mean": np.mean(values),
        "Standard deviation": np.std(values, ddof=1),
        "Median": np.median(values),
        "Minimum": np.min(values),
        "Maximum": np.max(values),
        "Q1": np.percentile(values, 25),
        "Q3": np.percentile(values, 75),
        "IQR": (
            np.percentile(values, 75)
            - np.percentile(values, 25)
        )
    }


train_stats = calculate_statistics(train)
test_stats = calculate_statistics(test)

statistics_df = pd.DataFrame({
    "Training": train_stats,
    "Test": test_stats
})

print("\n===== DESCRIPTIVE STATISTICS =====")
print(statistics_df.round(4))

statistics_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "PIC50_DESCRIPTIVE_STATISTICS.csv"
    )
)

# ============================================================
# 7. STATISTICAL TESTS
# ============================================================

mw_stat, mw_p = mannwhitneyu(
    train,
    test,
    alternative="two-sided"
)

ks_stat, ks_p = ks_2samp(
    train,
    test,
    alternative="two-sided",
    method="auto"
)

t_stat, t_p = ttest_ind(
    train,
    test,
    equal_var=False
)

print("\n===== STATISTICAL TESTS =====")

print("\nMann-Whitney U test")
print(f"Statistic: {mw_stat:.4f}")
print(f"p-value: {mw_p:.8g}")

print("\nKolmogorov-Smirnov test")
print(f"Statistic: {ks_stat:.4f}")
print(f"p-value: {ks_p:.8g}")

print("\nWelch's t-test")
print(f"Statistic: {t_stat:.4f}")
print(f"p-value: {t_p:.8g}")

tests_df = pd.DataFrame([
    {
        "Test": "Mann-Whitney U",
        "Statistic": mw_stat,
        "p_value": mw_p
    },
    {
        "Test": "Kolmogorov-Smirnov",
        "Statistic": ks_stat,
        "p_value": ks_p
    },
    {
        "Test": "Welch t-test",
        "Statistic": t_stat,
        "p_value": t_p
    }
])

tests_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "PIC50_STATISTICAL_TESTS.csv"
    ),
    index=False
)

# ============================================================
# 8. HISTOGRAM
# ============================================================

plt.figure(figsize=(9, 6))

plt.hist(
    train,
    bins=30,
    alpha=0.6,
    density=True,
    label="Training"
)

plt.hist(
    test,
    bins=30,
    alpha=0.6,
    density=True,
    label="Test"
)

plt.xlabel("Experimental pIC50")
plt.ylabel("Density")

plt.title(
    "pIC50 Distribution: KS Training vs Test"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "PIC50_HISTOGRAM.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 9. BOXPLOT
# ============================================================

plt.figure(figsize=(7, 6))

plt.boxplot(
    [train, test],
    tick_labels=["Training", "Test"],
    showmeans=True
)

plt.ylabel("Experimental pIC50")

plt.title(
    "pIC50 Distribution Comparison"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "PIC50_BOXPLOT.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 10. EMPIRICAL CUMULATIVE DISTRIBUTION
# ============================================================

def empirical_cdf(values):

    sorted_values = np.sort(values)

    probabilities = (
        np.arange(1, len(sorted_values) + 1)
        / len(sorted_values)
    )

    return sorted_values, probabilities


train_x, train_cdf = empirical_cdf(train)
test_x, test_cdf = empirical_cdf(test)

plt.figure(figsize=(9, 6))

plt.plot(
    train_x,
    train_cdf,
    label="Training"
)

plt.plot(
    test_x,
    test_cdf,
    label="Test"
)

plt.xlabel("Experimental pIC50")
plt.ylabel("Cumulative probability")

plt.title(
    "Empirical Cumulative Distribution of pIC50"
)

plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "PIC50_EMPIRICAL_CDF.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n==========================================")
print(" FINAL pIC50 DISTRIBUTION ANALYSIS")
print("==========================================")

print(
    f"Mean difference (Test - Train): "
    f"{np.mean(test) - np.mean(train):.4f}"
)

print(
    f"Median difference (Test - Train): "
    f"{np.median(test) - np.median(train):.4f}"
)

print("\nKolmogorov-Smirnov test:")

if ks_p < 0.05:
    print("Statistically significant distribution difference.")
else:
    print("No statistically significant distribution difference detected.")

print("\n===== OUTPUT DIRECTORY =====")
print(OUTPUT_DIR)

print("\nAnalysis completed successfully.")

