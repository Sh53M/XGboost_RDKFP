
import os
import pandas as pd

BASE_DIR = "/mnt/dados/PROJECT_TRAINING/sheida"

INPUT_FILE = os.path.join(
    BASE_DIR,
    "SCAFFOLD_VALIDATION",
    "ALL_7167_MODEL_SAMPLES_SCAFFOLD_AUDIT.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "SCAFFOLD_VALIDATION")

df = pd.read_csv(INPUT_FILE)

# ============================================================
# 1. UNRESOLVED SAMPLES
# ============================================================

print("\n" + "=" * 65)
print("1. UNRESOLVED SAMPLES")
print("=" * 65)

unresolved = df[df["common_scaffold"].isna()]

print("\nNumber of unresolved samples:", len(unresolved))

print(
    unresolved[
        [
            "dataset",
            "model_row_index",
            "pIC50",
            "number_of_candidates",
            "candidate_ids",
            "candidate_scaffolds",
            "mapping_status"
        ]
    ].to_string(index=False)
)

unresolved.to_csv(
    os.path.join(OUTPUT_DIR, "UNRESOLVED_7_SAMPLES.csv"),
    index=False
)

# ============================================================
# 2. ACYCLIC COMPOUNDS
# ============================================================

print("\n" + "=" * 65)
print("2. ACYCLIC COMPOUNDS")
print("=" * 65)

acyclic = df[df["common_scaffold"] == "ACYCLIC"]

print("\nTotal acyclic samples:", len(acyclic))

print("\nAcyclic samples by dataset:")

print(
    acyclic["dataset"].value_counts().to_string()
)

# ============================================================
# 3. SCAFFOLD OVERLAP BETWEEN ORIGINAL TRAIN AND TEST
# ============================================================

print("\n" + "=" * 65)
print("3. SCAFFOLD OVERLAP BETWEEN TRAIN AND TEST")
print("=" * 65)

# Exclude unresolved samples and acyclic molecules
valid = df[
    df["common_scaffold"].notna()
    & (df["common_scaffold"] != "ACYCLIC")
]

train = valid[valid["dataset"] == "TRAIN"]
test = valid[valid["dataset"] == "TEST"]

train_scaffolds = set(train["common_scaffold"])
test_scaffolds = set(test["common_scaffold"])

shared_scaffolds = train_scaffolds.intersection(
    test_scaffolds
)

test_only_scaffolds = test_scaffolds - train_scaffolds

print("\nTraining unique scaffolds:", len(train_scaffolds))
print("Test unique scaffolds:", len(test_scaffolds))

print("Scaffolds shared between train and test:", len(shared_scaffolds))

print("Scaffolds exclusive to test:", len(test_only_scaffolds))

print(
    "\nPercentage of test scaffolds also present in training:",
    round(
        100 * len(shared_scaffolds) / len(test_scaffolds),
        2
    ) if test_scaffolds else 0,
    "%"
)

# Count samples in test belonging to scaffolds already in training
test_samples_with_seen_scaffolds = test[
    test["common_scaffold"].isin(train_scaffolds)
]

test_samples_with_unseen_scaffolds = test[
    ~test["common_scaffold"].isin(train_scaffolds)
]

print(
    "\nTest samples with scaffolds already in training:",
    len(test_samples_with_seen_scaffolds)
)

print(
    "Test samples with scaffolds absent from training:",
    len(test_samples_with_unseen_scaffolds)
)

# ============================================================
# 4. TOP 20 MOST FREQUENT SCAFFOLDS
# ============================================================

print("\n" + "=" * 65)
print("4. TOP 20 MOST FREQUENT SCAFFOLDS")
print("=" * 65)

scaffold_counts = (
    valid.groupby("common_scaffold")
    .agg(
        total_samples=("model_row_index", "count"),
        train_samples=(
            "dataset",
            lambda x: (x == "TRAIN").sum()
        ),
        test_samples=(
            "dataset",
            lambda x: (x == "TEST").sum()
        )
    )
    .sort_values("total_samples", ascending=False)
)

print("\n", scaffold_counts.head(20).to_string())

scaffold_counts.to_csv(
    os.path.join(OUTPUT_DIR, "SCAFFOLD_FREQUENCY_AND_OVERLAP.csv")
)

# ============================================================
# 5. SAVE SHARED SCAFFOLDS
# ============================================================

shared_df = scaffold_counts.loc[
    scaffold_counts.index.isin(shared_scaffolds)
].sort_values("total_samples", ascending=False)

shared_df.to_csv(
    os.path.join(OUTPUT_DIR, "SHARED_TRAIN_TEST_SCAFFOLDS.csv")
)

print("\n" + "=" * 65)
print("DIAGNOSTICS COMPLETED")
print("=" * 65)

print("\nFiles saved in:")
print(OUTPUT_DIR)
