
import os
import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE = "/mnt/dados/PROJECT_TRAINING/sheida"

AUDIT_PATH = os.path.join(
    BASE,
    "SCAFFOLD_VALIDATION",
    "ALL_7167_MODEL_SAMPLES_SCAFFOLD_AUDIT.csv"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "SCAFFOLD_VALIDATION",
    "SCAFFOLD_AWARE_KS_SPLIT"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_FRACTION = 0.80

# ============================================================
# 2. LOAD ORIGINAL FEATURES AND ACTIVITIES
# ============================================================

X_train_original = np.load(
    os.path.join(BASE, "RAW_PLIP_RDK_X_train.npy")
)

X_test_original = np.load(
    os.path.join(BASE, "RAW_PLIP_RDK_X_test.npy")
)

y_train_original = np.load(
    os.path.join(BASE, "RAW_PLIP_RDK_y_train.npy")
)

y_test_original = np.load(
    os.path.join(BASE, "RAW_PLIP_RDK_y_test.npy")
)

X = np.concatenate(
    [X_train_original, X_test_original],
    axis=0
)

y = np.concatenate(
    [y_train_original, y_test_original],
    axis=0
)

# ============================================================
# 3. LOAD AND ALIGN SCAFFOLD AUDIT
# ============================================================

audit = pd.read_csv(AUDIT_PATH)

train_audit = (
    audit[audit["dataset"] == "TRAIN"]
    .sort_values("model_row_index")
)

test_audit = (
    audit[audit["dataset"] == "TEST"]
    .sort_values("model_row_index")
)

audit = pd.concat(
    [train_audit, test_audit],
    ignore_index=True
)

assert len(audit) == len(X) == len(y)

assert np.allclose(
    audit["pIC50"].values,
    y,
    atol=1e-6
)

# ============================================================
# 4. RETAIN ONLY UNAMBIGUOUS SCAFFOLD ASSIGNMENTS
# ============================================================

valid_mask = (
    audit["common_scaffold"].notna()
    &
    (audit["common_scaffold"].astype(str).str.strip() != "")
)

X_valid = X[valid_mask.to_numpy()]
y_valid = y[valid_mask.to_numpy()]

valid_audit = (
    audit.loc[valid_mask]
    .copy()
    .reset_index(drop=True)
)

groups = valid_audit["common_scaffold"].astype(str).values

# ============================================================
# 5. REPRESENT EACH SCAFFOLD BY ITS MEAN FEATURE VECTOR
# ============================================================

group_codes, unique_scaffolds = pd.factorize(
    groups,
    sort=True
)

n_groups = len(unique_scaffolds)
n_features = X_valid.shape[1]

group_vectors = np.zeros(
    (n_groups, n_features),
    dtype=np.float64
)

np.add.at(
    group_vectors,
    group_codes,
    X_valid
)

group_sizes = np.bincount(
    group_codes,
    minlength=n_groups
)

group_vectors /= group_sizes[:, None]

print("\n===== SCAFFOLD REPRESENTATION =====")
print("Valid compounds:", len(X_valid))
print("Unique scaffolds:", n_groups)
print("Features per scaffold:", n_features)

# ============================================================
# 6. CALCULATE DISTANCES BETWEEN SCAFFOLD REPRESENTATIONS
# ============================================================

print("\nCalculating scaffold distances...")

distance_matrix = cdist(
    group_vectors,
    group_vectors,
    metric="euclidean"
)

# ============================================================
# 7. GROUP-LEVEL KENNARD-STONE SELECTION
# ============================================================

print("\nStarting scaffold-aware KS selection...")

# Initial pair: two most distant scaffold representations

first_i, first_j = np.unravel_index(
    np.argmax(distance_matrix),
    distance_matrix.shape
)

selected_order = [first_i, first_j]

# Minimum distance from each group to selected groups

min_distances = np.minimum(
    distance_matrix[:, first_i],
    distance_matrix[:, first_j]
)

min_distances[first_i] = -np.inf
min_distances[first_j] = -np.inf

# Iteratively select the most distant remaining scaffold

while len(selected_order) < n_groups:

    next_group = int(np.argmax(min_distances))

    selected_order.append(next_group)

    min_distances = np.minimum(
        min_distances,
        distance_matrix[:, next_group]
    )

    min_distances[selected_order] = -np.inf

print("KS ordering completed.")
print("Scaffolds ordered:", len(selected_order))

# ============================================================
# 8. SELECT TRAINING SCAFFOLDS
# ============================================================

target_train_samples = int(
    round(TRAIN_FRACTION * len(X_valid))
)

ordered_group_sizes = group_sizes[selected_order]

cumulative_samples = np.cumsum(
    ordered_group_sizes
)

# Choose the KS prefix closest to the target sample count.
# Keep at least one scaffold in each set.

possible_k = np.arange(1, n_groups)

best_k = possible_k[
    np.argmin(
        np.abs(
            cumulative_samples[possible_k - 1]
            - target_train_samples
        )
    )
]

train_group_codes = set(
    selected_order[:best_k]
)

test_group_codes = set(
    selected_order[best_k:]
)

# ============================================================
# 9. CREATE TRAINING AND TEST INDICES
# ============================================================

train_mask = np.isin(
    group_codes,
    list(train_group_codes)
)

test_mask = ~train_mask

train_idx = np.flatnonzero(train_mask)
test_idx = np.flatnonzero(test_mask)

X_train = X_valid[train_idx]
X_test = X_valid[test_idx]

y_train = y_valid[train_idx]
y_test = y_valid[test_idx]

train_audit_final = valid_audit.iloc[train_idx].copy()
test_audit_final = valid_audit.iloc[test_idx].copy()

# ============================================================
# 10. VERIFY SCAFFOLD SEPARATION
# ============================================================

train_scaffolds = set(
    train_audit_final["common_scaffold"]
)

test_scaffolds = set(
    test_audit_final["common_scaffold"]
)

shared_scaffolds = train_scaffolds.intersection(
    test_scaffolds
)

assert len(shared_scaffolds) == 0

assert len(train_idx) + len(test_idx) == len(X_valid)

# ============================================================
# 11. SAVE ARRAYS AND AUDIT FILES
# ============================================================

np.save(
    os.path.join(OUTPUT_DIR, "X_train_KS_scaffold.npy"),
    X_train
)

np.save(
    os.path.join(OUTPUT_DIR, "X_test_KS_scaffold.npy"),
    X_test
)

np.save(
    os.path.join(OUTPUT_DIR, "y_train_KS_scaffold.npy"),
    y_train
)

np.save(
    os.path.join(OUTPUT_DIR, "y_test_KS_scaffold.npy"),
    y_test
)

train_audit_final.to_csv(
    os.path.join(OUTPUT_DIR, "TRAIN_KS_SCAFFOLD.csv"),
    index=False
)

test_audit_final.to_csv(
    os.path.join(OUTPUT_DIR, "TEST_KS_SCAFFOLD.csv"),
    index=False
)

# Save the KS scaffold ordering

ks_order_df = pd.DataFrame({
    "KS_order": np.arange(1, n_groups + 1),
    "scaffold": [unique_scaffolds[i] for i in selected_order],
    "number_of_compounds": [
        group_sizes[i] for i in selected_order
    ],
    "assigned_to": [
        "TRAIN" if i in train_group_codes else "TEST"
        for i in selected_order
    ]
})

ks_order_df.to_csv(
    os.path.join(OUTPUT_DIR, "KS_SCAFFOLD_ORDER.csv"),
    index=False
)

# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n==========================================")
print(" SCAFFOLD-AWARE KS SPLIT RESULTS")
print("==========================================")

print("\nTRAINING SET")
print("Samples:", len(X_train))
print("Scaffolds:", len(train_scaffolds))
print("Features:", X_train.shape)

print("\nTEST SET")
print("Samples:", len(X_test))
print("Scaffolds:", len(test_scaffolds))
print("Features:", X_test.shape)

print("\nSAMPLE PROPORTIONS")
print(
    "Training: {:.2f}%".format(
        100 * len(X_train) / len(X_valid)
    )
)

print(
    "Test: {:.2f}%".format(
        100 * len(X_test) / len(X_valid)
    )
)

print("\nSCAFFOLD OVERLAP:", len(shared_scaffolds))

print("\nPIC50 DISTRIBUTION")

print("Training mean:", np.mean(y_train))
print("Training SD:", np.std(y_train))

print("Test mean:", np.mean(y_test))
print("Test SD:", np.std(y_test))

print("\nEXCLUDED COMPOUNDS:", len(X) - len(X_valid))

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nScaffold-aware KS splitting completed.")

