
import os
import numpy as np
import pandas as pd
from rdkit import Chem

BASE_DIR = "/mnt/dados/PROJECT_TRAINING/sheida"

# Load model arrays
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

# Load original curated compounds
df = pd.read_csv(
    os.path.join(
        BASE_DIR,
        "data_approved_in_lipinski_exact_ic50.csv"
    )
)

# ============================================================
# 1. INVESTIGATE FIVE AMBIGUOUS MODEL ROWS
# ============================================================

print("\n" + "=" * 65)
print("1. COMPLETE FEATURE VECTOR COMPARISON")
print("=" * 65)

reference = X_train[2317]

print("\nReference: TRAIN row 2317")
print("pIC50:", y_train[2317])

print("\nComparison with other samples:")

suspected_samples = [
    ("TEST", 193, X_test[193], y_test[193]),
    ("TEST", 194, X_test[194], y_test[194]),
    ("TEST", 196, X_test[196], y_test[196]),
    ("TEST", 404, X_test[404], y_test[404])
]

for name, index, features, activity in suspected_samples:

    same_rdk = np.array_equal(
        reference[:2048],
        features[:2048]
    )

    same_plip = np.array_equal(
        reference[2048:],
        features[2048:]
    )

    same_full = np.array_equal(
        reference,
        features
    )

    print(f"\n{name} row {index}")

    print("pIC50:", activity)

    print("Same RDK fingerprint:", same_rdk)

    print("Same PLIP features:", same_plip)

    print("Identical complete feature vector:", same_full)

    print(
        "Maximum absolute feature difference:",
        np.max(np.abs(reference - features))
    )

# ============================================================
# 2. SEARCH FOR EXACT FULL-FEATURE DUPLICATES
#    BETWEEN THE COMPLETE TRAIN AND TEST SETS
# ============================================================

print("\n" + "=" * 65)
print("2. EXACT TRAIN/TEST FEATURE DUPLICATES")
print("=" * 65)

def feature_key(row):

    return np.round(
        row.astype(np.float64),
        decimals=8
    ).tobytes()

train_map = {}

for i, row in enumerate(X_train):

    key = feature_key(row)

    train_map.setdefault(key, []).append(i)

duplicate_groups = []

for j, row in enumerate(X_test):

    key = feature_key(row)

    if key in train_map:

        for i in train_map[key]:

            duplicate_groups.append({

                "train_row": i,

                "test_row": j,

                "train_pIC50": float(y_train[i]),

                "test_pIC50": float(y_test[j]),

                "same_pIC50": bool(
                    np.isclose(
                        y_train[i],
                        y_test[j],
                        atol=1e-8
                    )
                )
            })

duplicates_df = pd.DataFrame(duplicate_groups)

print("\nExact feature-vector matches:", len(duplicates_df))

if len(duplicates_df) > 0:

    print(
        duplicates_df.to_string(index=False)
    )

    duplicates_df.to_csv(
        os.path.join(
            BASE_DIR,
            "SCAFFOLD_VALIDATION",
            "TRAIN_TEST_EXACT_FEATURE_DUPLICATES.csv"
        ),
        index=False
    )

# ============================================================
# 3. INVESTIGATE INVALID SMILES
# ============================================================

print("\n" + "=" * 65)
print("3. INVESTIGATION OF INVALID SMILES")
print("=" * 65)

target_ids = ["535954", "535966"]

df["normalized_id"] = (
    pd.to_numeric(df["Name"], errors="coerce")
    .apply(
        lambda x: str(int(x)) if pd.notna(x) else None
    )
)

for compound_id in target_ids:

    records = df[
        df["normalized_id"] == compound_id
    ]

    print("\nCompound ID:", compound_id)

    if records.empty:

        print("ID not found in curated dataset.")
        continue

    for column in ["smiles", "smiles_canonicos"]:

        smiles = records.iloc[0][column]

        print(f"\n{column}:")
        print(smiles)

        mol = Chem.MolFromSmiles(str(smiles))

        print(
            "RDKit parsing:",
            "SUCCESS" if mol is not None else "FAILED"
        )

print("\nDiagnostic completed.")
