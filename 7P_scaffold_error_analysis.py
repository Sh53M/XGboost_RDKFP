
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr

# ============================================================
# PATHS
# ============================================================

BASE_DIR = "/mnt/dados/PROJECT_TRAINING/sheida"

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "SCAFFOLD_VALIDATION",
    "XGBOOST_KS_SCAFFOLD_RESULTS"
)

INPUT_FILE = os.path.join(
    RESULTS_DIR,
    "TEST_PREDICTIONS.csv"
)

OUTPUT_DIR = os.path.join(
    RESULTS_DIR,
    "SCAFFOLD_ERROR_ANALYSIS"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD TEST PREDICTIONS
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "pIC50",
    "predicted_pIC50",
    "common_scaffold"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns in TEST_PREDICTIONS.csv: {missing}"
    )

df["pIC50"] = pd.to_numeric(
    df["pIC50"], errors="coerce"
)

df["predicted_pIC50"] = pd.to_numeric(
    df["predicted_pIC50"], errors="coerce"
)

df = df.dropna(
    subset=[
        "pIC50",
        "predicted_pIC50",
        "common_scaffold"
    ]
).copy()

# ============================================================
# CALCULATE COMPOUND-LEVEL ERRORS
# ============================================================

# Residual = experimental pIC50 - predicted pIC50

df["residual"] = (
    df["pIC50"] - df["predicted_pIC50"]
)

df["absolute_error"] = np.abs(
    df["residual"]
)

df["squared_error"] = (
    df["residual"] ** 2
)

# ============================================================
# OVERALL TEST-SET PERFORMANCE
# ============================================================

overall_mae = df["absolute_error"].mean()

overall_rmse = np.sqrt(
    df["squared_error"].mean()
)

overall_bias = df["residual"].mean()

overall_median_ae = df["absolute_error"].median()

overall_r2 = 1 - (
    df["squared_error"].sum()
    /
    ((df["pIC50"] - df["pIC50"].mean()) ** 2).sum()
)

print("\n" + "=" * 65)
print("OVERALL TEST-SET ERROR ANALYSIS")
print("=" * 65)

print(f"Number of compounds: {len(df)}")
print(f"Number of scaffolds: {df['common_scaffold'].nunique()}")

print(f"\nR²:              {overall_r2:.4f}")
print(f"MAE:             {overall_mae:.4f}")
print(f"RMSE:            {overall_rmse:.4f}")
print(f"Mean residual:   {overall_bias:.4f}")
print(f"Median abs error:{overall_median_ae:.4f}")

# ============================================================
# SCAFFOLD-LEVEL ERROR ANALYSIS
# ============================================================

scaffold_stats = (
    df.groupby("common_scaffold")
    .agg(
        number_of_compounds=("absolute_error", "size"),
        mean_pIC50=("pIC50", "mean"),
        mean_predicted_pIC50=("predicted_pIC50", "mean"),
        mean_residual=("residual", "mean"),
        median_residual=("residual", "median"),
        MAE=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median"),
        RMSE=("squared_error", lambda x: np.sqrt(x.mean())),
        maximum_absolute_error=("absolute_error", "max"),
        total_absolute_error=("absolute_error", "sum"),
        total_squared_error=("squared_error", "sum")
    )
    .reset_index()
)

# Error contribution from each scaffold

total_absolute_error = df["absolute_error"].sum()
total_squared_error = df["squared_error"].sum()

scaffold_stats["absolute_error_contribution_pct"] = (
    100
    * scaffold_stats["total_absolute_error"]
    / total_absolute_error
)

scaffold_stats["squared_error_contribution_pct"] = (
    100
    * scaffold_stats["total_squared_error"]
    / total_squared_error
)

# Sort by MAE

scaffold_stats = scaffold_stats.sort_values(
    "MAE",
    ascending=False
).reset_index(drop=True)

scaffold_stats["MAE_rank"] = (
    np.arange(1, len(scaffold_stats) + 1)
)

# Save scaffold-level results

scaffold_stats.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "SCAFFOLD_LEVEL_ERROR_ANALYSIS.csv"
    ),
    index=False
)

# ============================================================
# SCAFFOLD ERROR CONCENTRATION
# ============================================================

print("\n" + "=" * 65)
print("ERROR CONCENTRATION ACROSS SCAFFOLDS")
print("=" * 65)

n_scaffolds = len(scaffold_stats)

for percentage in [5, 10, 20]:

    n_top = max(
        1,
        int(np.ceil(n_scaffolds * percentage / 100))
    )

    top_scaffolds = scaffold_stats.head(n_top)

    abs_contribution = (
        top_scaffolds["total_absolute_error"].sum()
        / total_absolute_error
        * 100
    )

    squared_contribution = (
        top_scaffolds["total_squared_error"].sum()
        / total_squared_error
        * 100
    )

    print(f"\nTop {percentage}% of scaffolds:")
    print(f"Number of scaffolds: {n_top}")
    print(
        f"Contribution to total absolute error: "
        f"{abs_contribution:.2f}%"
    )
    print(
        f"Contribution to total squared error: "
        f"{squared_contribution:.2f}%"
    )

# ============================================================
# SCAFFOLD SIZE VS PREDICTION ERROR
# ============================================================

print("\n" + "=" * 65)
print("RELATIONSHIP BETWEEN SCAFFOLD SIZE AND ERROR")
print("=" * 65)

rho_mae, p_mae = spearmanr(
    scaffold_stats["number_of_compounds"],
    scaffold_stats["MAE"]
)

rho_rmse, p_rmse = spearmanr(
    scaffold_stats["number_of_compounds"],
    scaffold_stats["RMSE"]
)

print("\nSpearman correlation:")

print(
    f"Scaffold size vs MAE: "
    f"rho = {rho_mae:.4f}, p = {p_mae:.6g}"
)

print(
    f"Scaffold size vs RMSE: "
    f"rho = {rho_rmse:.4f}, p = {p_rmse:.6g}"
)

# Save correlation results

correlation_results = pd.DataFrame({
    "comparison": [
        "Scaffold size vs MAE",
        "Scaffold size vs RMSE"
    ],
    "spearman_rho": [
        rho_mae,
        rho_rmse
    ],
    "p_value": [
        p_mae,
        p_rmse
    ]
})

correlation_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "SCAFFOLD_SIZE_ERROR_CORRELATIONS.csv"
    ),
    index=False
)

# ============================================================
# ERROR DISTRIBUTION BY SCAFFOLD SIZE
# ============================================================

# Divide scaffolds into size categories

def scaffold_size_category(n):

    if n == 1:
        return "1 compound"

    elif n <= 5:
        return "2-5 compounds"

    elif n <= 10:
        return "6-10 compounds"

    else:
        return ">10 compounds"


scaffold_stats["size_category"] = (
    scaffold_stats["number_of_compounds"]
    .apply(scaffold_size_category)
)

size_summary = (
    scaffold_stats.groupby("size_category")
    .agg(
        number_of_scaffolds=("common_scaffold", "count"),
        total_compounds=("number_of_compounds", "sum"),
        mean_MAE=("MAE", "mean"),
        median_MAE=("MAE", "median"),
        mean_RMSE=("RMSE", "mean"),
        mean_absolute_bias=("mean_residual", "mean")
    )
    .reset_index()
)

size_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "ERROR_BY_SCAFFOLD_SIZE_CATEGORY.csv"
    ),
    index=False
)

print("\nError by scaffold-size category:")
print(size_summary.to_string(index=False))

# ============================================================
# COMPOUND-LEVEL ERROR SUMMARY
# ============================================================

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "TEST_COMPOUND_LEVEL_ERRORS.csv"
    ),
    index=False
)

# ============================================================
# IDENTIFY HIGH-ERROR SCAFFOLDS
# ============================================================

# Top 20 scaffolds ranked by MAE

top20 = scaffold_stats.head(20).copy()

top20.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "TOP20_SCAFFOLDS_BY_MAE.csv"
    ),
    index=False
)

print("\n" + "=" * 65)
print("TOP 20 SCAFFOLDS WITH HIGHEST MAE")
print("=" * 65)

print(
    top20[
        [
            "MAE_rank",
            "number_of_compounds",
            "MAE",
            "RMSE",
            "mean_residual",
            "absolute_error_contribution_pct"
        ]
    ].to_string(index=False)
)

# ============================================================
# PLOT 1: DISTRIBUTION OF SIGNED RESIDUALS
# ============================================================

plt.figure(figsize=(8, 6))

plt.hist(
    df["residual"],
    bins=40,
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Zero residual"
)

plt.axvline(
    overall_bias,
    linestyle=":",
    linewidth=2,
    label=f"Mean residual = {overall_bias:.3f}"
)

plt.xlabel("Residual (experimental - predicted pIC50)")
plt.ylabel("Number of compounds")
plt.title("Distribution of Prediction Residuals")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "01_RESIDUAL_DISTRIBUTION.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# PLOT 2: DISTRIBUTION OF ABSOLUTE ERRORS
# ============================================================

plt.figure(figsize=(8, 6))

plt.hist(
    df["absolute_error"],
    bins=40,
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    overall_mae,
    linestyle="--",
    linewidth=2,
    label=f"MAE = {overall_mae:.3f}"
)

plt.xlabel("Absolute error (pIC50)")
plt.ylabel("Number of compounds")
plt.title("Distribution of Absolute Prediction Errors")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "02_ABSOLUTE_ERROR_DISTRIBUTION.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# PLOT 3: SCAFFOLD SIZE VS MAE
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    scaffold_stats["number_of_compounds"],
    scaffold_stats["MAE"],
    alpha=0.7
)

plt.xlabel("Number of compounds per scaffold")
plt.ylabel("Scaffold MAE")
plt.title(
    f"Scaffold Size vs MAE "
    f"(Spearman rho = {rho_mae:.3f}, p = {p_mae:.3g})"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "03_SCAFFOLD_SIZE_VS_MAE.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# PLOT 4: TOP 20 SCAFFOLDS BY MAE
# ============================================================

plt.figure(figsize=(10, 8))

plot_data = top20.sort_values(
    "MAE",
    ascending=True
)

plt.barh(
    plot_data["MAE_rank"].astype(str),
    plot_data["MAE"]
)

plt.xlabel("MAE (pIC50)")
plt.ylabel("Scaffold rank")
plt.title("Top 20 Scaffolds with Highest Prediction Error")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "04_TOP20_SCAFFOLD_MAE.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# PLOT 5: CUMULATIVE ERROR CONTRIBUTION
# ============================================================

contribution_data = scaffold_stats.sort_values(
    "total_absolute_error",
    ascending=False
).copy()

contribution_data["cumulative_error_pct"] = (
    contribution_data["total_absolute_error"].cumsum()
    / total_absolute_error
    * 100
)

plt.figure(figsize=(8, 6))

plt.plot(
    np.arange(1, len(contribution_data) + 1),
    contribution_data["cumulative_error_pct"],
    linewidth=2
)

plt.axhline(
    80,
    linestyle="--",
    label="80% of total absolute error"
)

plt.xlabel("Number of scaffolds (ranked by error contribution)")
plt.ylabel("Cumulative contribution to total absolute error (%)")
plt.title("Cumulative Scaffold Contribution to Prediction Error")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "05_CUMULATIVE_SCAFFOLD_ERROR_CONTRIBUTION.png"
    ),
    dpi=300
)

plt.close()

# Save cumulative contribution table

contribution_data.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "CUMULATIVE_SCAFFOLD_ERROR_CONTRIBUTION.csv"
    ),
    index=False
)

# ============================================================
# SAVE OVERALL SUMMARY
# ============================================================

summary = pd.DataFrame({
    "metric": [
        "Number of test compounds",
        "Number of test scaffolds",
        "R2",
        "MAE",
        "RMSE",
        "Mean residual",
        "Median absolute error",
        "Spearman scaffold size vs MAE",
        "Spearman scaffold size vs RMSE"
    ],
    "value": [
        len(df),
        df["common_scaffold"].nunique(),
        overall_r2,
        overall_mae,
        overall_rmse,
        overall_bias,
        overall_median_ae,
        rho_mae,
        rho_rmse
    ]
})

summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "OVERALL_SCAFFOLD_ERROR_SUMMARY.csv"
    ),
    index=False
)

# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("SCAFFOLD ERROR ANALYSIS COMPLETED")
print("=" * 65)

print(f"\nResults saved in:\n{OUTPUT_DIR}")

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(f" - {filename}")

print("\n" + "=" * 65)
print("END OF ANALYSIS")
print("=" * 65)
