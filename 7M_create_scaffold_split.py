
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

BASE = "/mnt/dados/PROJECT_TRAINING/sheida"

AUDIT_PATH = os.path.join(
    BASE,
    "SCAFFOLD_VALIDATION",
    "ALL_7167_MODEL_SAMPLES_SCAFFOLD_AUDIT.csv"
)

OUTPUT_DIR = os.path.join(
    BASE,
    "SCAFFOLD_VALIDATION",
    "SCAFFOLD_SPLIT_80_20"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 1. LOAD ORIGINAL ARRAYS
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

# ============================================================
# 2. LOAD SCAFFOLD AUDIT
# ============================================================

df = pd.read_csv(AUDIT_PATH)

train_audit = (
    df[df["dataset"] == "TRAIN"]
    .sort_values("model_row_index")
    .reset_index(drop=True)
)

test_audit = (
    df[df["dataset"] == "TEST"]
    .sort_values("model_row_index")
    .reset_index(drop=True)
)

# ============================================================
# 3. VERIFY ALIGNMENT
# ============================================================

assert len(train_audit) == len(X_train_original)
assert len(test_audit) == len(X_test_original)

assert np.allclose(
    train_audit["pIC50"].values,
    y_train_original,
    atol=1e-6
)

assert np.allclose(
    test_audit["pIC50"].values,
    y_test_original,
    atol=1e-6
)

# ============================================================
# 4. COMBINE ORIGINAL DATASETS
# ============================================================

X = np.concatenate(
    [X_train_original, X_test_original],
    axis=0
)

y = np.concatenate(
    [y_train_original, y_test_original],
    axis=0
)

audit = pd.concat(
    [train_audit, test_audit],
    ignore_index=True
)

assert len(X) == len(y) == len(audit) == 7167

# ============================================================
# 5. EXCLUDE UNRESOLVED SCAFFOLDS
# ============================================================

valid_mask = (
    audit["common_scaffold"].notna()
    &
    (audit["common_scaffold"].astype(str).str.strip() != "")
)

X_valid = X[valid_mask.to_numpy()]
y_valid = y[valid_mask.to_numpy()]

valid_audit = audit.loc[valid_mask].copy().reset_index(drop=True)

groups = valid_audit["common_scaffold"].astype(str).values

print("\n===== DATASET PREPARATION =====")
print("Original samples:", len(X))
print("Valid scaffold samples:", len(X_valid))
print("Excluded samples:", len(X) - len(X_valid))
print("Unique scaffolds:", len(np.unique(groups)))

# ============================================================
# 6. SCAFFOLD-BASED SPLIT
# ============================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X_valid, y_valid, groups=groups)
)

X_scaffold_train = X_valid[train_idx]
X_scaffold_test = X_valid[test_idx]

y_scaffold_train = y_valid[train_idx]
y_scaffold_test = y_valid[test_idx]

train_audit_final = valid_audit.iloc[train_idx].copy()
test_audit_final = valid_audit.iloc[test_idx].copy()

# ============================================================
# 7. VERIFY SCAFFOLD SEPARATION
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

# ============================================================
# 8. SAVE NEW DATASETS
# ============================================================

np.save(
    os.path.join(OUTPUT_DIR, "X_train_scaffold.npy"),
    X_scaffold_train
)

np.save(
    os.path.join(OUTPUT_DIR, "X_test_scaffold.npy"),
    X_scaffold_test
)

np.save(
    os.path.join(OUTPUT_DIR, "y_train_scaffold.npy"),
    y_scaffold_train
)

np.save(
    os.path.join(OUTPUT_DIR, "y_test_scaffold.npy"),
    y_scaffold_test
)

train_audit_final.to_csv(
    os.path.join(OUTPUT_DIR, "TRAIN_SCAFFOLD.csv"),
    index=False
)

test_audit_final.to_csv(
    os.path.join(OUTPUT_DIR, "TEST_SCAFFOLD.csv"),
    index=False
)

# ============================================================
# 9. FINAL REPORT
# ============================================================

print("\n===== SCAFFOLD-BASED SPLIT RESULTS =====")

print("\nTraining set:")
print("Samples:", len(train_idx))
print("Scaffolds:", len(train_scaffolds))
print("Features:", X_scaffold_train.shape)

print("\nTest set:")
print("Samples:", len(test_idx))
print("Scaffolds:", len(test_scaffolds))
print("Features:", X_scaffold_test.shape)

print("\nSample proportions:")
print("Training: {:.2f}%".format(
    100 * len(train_idx) / len(X_valid)
))
print("Test: {:.2f}%".format(
    100 * len(test_idx) / len(X_valid)
))

print("\nScaffold overlap:", len(shared_scaffolds))

print("\n===== pIC50 DISTRIBUTION =====")
print("Training mean:", np.mean(y_scaffold_train))
print("Training SD:", np.std(y_scaffold_train))
print("Test mean:", np.mean(y_scaffold_test))
print("Test SD:", np.std(y_scaffold_test))

print("\n===== SAVED FILES =====")
print(OUTPUT_DIR)

print("\nScaffold separation successfully verified.")
