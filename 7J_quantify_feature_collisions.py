
import os
import numpy as np
import pandas as pd
from collections import defaultdict

BASE_DIR = "/mnt/dados/PROJECT_TRAINING/sheida"

X_train = np.load(
    os.path.join(BASE_DIR, "RAW_PLIP_RDK_X_train.npy")
)
X_test = np.load(
    os.path.join(BASE_DIR, "RAW_PLIP_RDK_X_test.npy")
)

y_train = np.load(
    os.path.join(BASE_DIR, "RAW_PLIP_RDK_y_train.npy")
)
y_test = np.load(
    os.path.join(BASE_DIR, "RAW_PLIP_RDK_y_test.npy")
)

OUTPUT_DIR = os.path.join(BASE_DIR, "SCAFFOLD_VALIDATION")

# ============================================================
# IDENTIFY EXACT FEATURE MATCHES
# ============================================================

def feature_key(row):
    return np.round(
        row.astype(np.float64), 8
    ).tobytes()


train_map = defaultdict(list)

for i, row in enumerate(X_train):
    train_map[feature_key(row)].append(i)


pairs = []

for j, row in enumerate(X_test):

    key = feature_key(row)

    if key in train_map:

        for i in train_map[key]:

            difference = float(y_train[i] - y_test[j])

            pairs.append({
                "train_row": i,
                "test_row": j,
                "train_pIC50": float(y_train[i]),
                "test_pIC50": float(y_test[j]),
                "absolute_pIC50_difference": abs(difference),
                "same_pIC50": bool(
                    np.isclose(
                        y_train[i],
                        y_test[j],
                        atol=1e-8,
                        rtol=0
                    )
                )
            })


df = pd.DataFrame(pairs)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FEATURE COLLISION ANALYSIS")
print("=" * 65)

print("\nTotal train/test matching pairs:", len(df))

print(
    "Pairs with identical pIC50:",
    int(df["same_pIC50"].sum())
)

print(
    "Pairs with conflicting pIC50:",
    int((~df["same_pIC50"]).sum())
)

print(
    "Unique test rows involved:",
    df["test_row"].nunique()
)

print(
    "Unique training rows involved:",
    df["train_row"].nunique()
)

print(
    "Unique train/test feature vectors:",
    df[["train_row", "test_row"]]
    .drop_duplicates()
    .shape[0]
)

# ============================================================
# CONFLICTING LABELS
# ============================================================

conflicting = df[~df["same_pIC50"]].copy()

print("\n===== CONFLICTING LABELS =====")

if len(conflicting):

    print(
        "Mean absolute pIC50 difference:",
        conflicting["absolute_pIC50_difference"].mean()
    )

    print(
        "Median absolute pIC50 difference:",
        conflicting["absolute_pIC50_difference"].median()
    )

    print(
        "Maximum absolute pIC50 difference:",
        conflicting["absolute_pIC50_difference"].max()
    )

    print("\nLargest 20 activity differences:")

    print(
        conflicting.sort_values(
            "absolute_pIC50_difference",
            ascending=False
        ).head(20).to_string(index=False)
    )

# ============================================================
# UNIQUE FEATURE GROUPS
# ============================================================

group_records = []

for key, train_indices in train_map.items():

    test_indices = [
        j for j, row in enumerate(X_test)
        if feature_key(row) == key
    ]

    if not test_indices:
        continue

    all_train_y = [float(y_train[i]) for i in train_indices]
    all_test_y = [float(y_test[j]) for j in test_indices]

    all_y = all_train_y + all_test_y

    group_records.append({

        "train_rows": ";".join(map(str, train_indices)),

        "test_rows": ";".join(map(str, test_indices)),

        "number_train_samples": len(train_indices),

        "number_test_samples": len(test_indices),

        "number_total_samples": len(all_y),

        "number_unique_pIC50": len(set(all_y)),

        "minimum_pIC50": min(all_y),

        "maximum_pIC50": max(all_y),

        "pIC50_range": max(all_y) - min(all_y)

    })


groups_df = pd.DataFrame(group_records)

print("\n===== UNIQUE FEATURE GROUPS =====")

print("Groups shared between train and test:", len(groups_df))

print(
    "Groups with more than one pIC50:",
    int((groups_df["number_unique_pIC50"] > 1).sum())
)

# ============================================================
# SAVE
# ============================================================

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "FEATURE_COLLISION_ALL_PAIRS.csv"
    ),
    index=False
)

groups_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "FEATURE_COLLISION_GROUPS.csv"
    ),
    index=False
)

print("\nResults saved in:", OUTPUT_DIR)
