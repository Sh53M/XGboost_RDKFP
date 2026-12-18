
import os
import numpy as np
import pandas as pd
from collections import defaultdict

BASE_DIR = "/mnt/dados/PROJECT_TRAINING/sheida"

OUTPUT_DIR = os.path.join(
    BASE_DIR, "SCAFFOLD_VALIDATION"
)

# ============================================================
# LOAD MODEL DATA
# ============================================================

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

# ============================================================
# LOAD ORIGINAL DATA
# ============================================================

rdk_df = pd.read_csv(
    os.path.join(BASE_DIR, "RDK_fingerprints.csv")
)

pic50_df = pd.read_csv(
    os.path.join(BASE_DIR, "pIC50_values.csv")
)

compounds_df = pd.read_csv(
    os.path.join(
        BASE_DIR,
        "data_approved_in_lipinski_exact_ic50.csv"
    )
)

# ============================================================
# NORMALIZE IDs
# ============================================================

def normalize_id(value):

    if pd.isna(value):
        return None

    try:
        return str(int(float(value)))
    except (ValueError, TypeError):
        return str(value).strip()


rdk_df["normalized_id"] = (
    rdk_df["id"].apply(normalize_id)
)

pic50_df["normalized_id"] = (
    pic50_df["id"].apply(normalize_id)
)

compounds_df["normalized_id"] = (
    compounds_df["Name"].apply(normalize_id)
)

# ============================================================
# BUILD RDK FINGERPRINT -> ALL CANDIDATE IDs
# ============================================================

fp_columns = [f"RDK_{i}" for i in range(2048)]

fingerprint_map = defaultdict(list)

for _, row in rdk_df.iterrows():

    fp = row[fp_columns].to_numpy(dtype=np.uint8)

    fingerprint_map[fp.tobytes()].append(
        row["normalized_id"]
    )

# ============================================================
# BUILD ID LOOKUP TABLES
# ============================================================

pic50_lookup = {}

for _, row in pic50_df.iterrows():

    pic50_lookup[row["normalized_id"]] = row["pIC50"]

compound_lookup = (
    compounds_df
    .drop_duplicates("normalized_id")
    .set_index("normalized_id")
    .to_dict("index")
)

# ============================================================
# COMBINE TRAIN AND TEST
# ============================================================

X = np.vstack([X_train, X_test])

y = np.concatenate([y_train, y_test])

split_labels = (
    ["TRAIN"] * len(X_train)
    + ["TEST"] * len(X_test)
)

# ============================================================
# GROUP IDENTICAL COMPLETE FEATURE VECTORS
# ============================================================

feature_groups = defaultdict(list)

for index, features in enumerate(X):

    key = np.round(
        features.astype(np.float64),
        decimals=8
    ).tobytes()

    feature_groups[key].append(index)

# Keep only groups with conflicting activity values
collision_groups = []

for key, indices in feature_groups.items():

    activities = [float(y[i]) for i in indices]

    if len(set(np.round(activities, 8))) > 1:

        collision_groups.append(indices)

# Sort by descending activity range
collision_groups.sort(
    key=lambda indices: (
        max(y[i] for i in indices)
        - min(y[i] for i in indices)
    ),
    reverse=True
)

print("\n" + "=" * 70)
print("FEATURE COLLISION COMPOUND INVESTIGATION")
print("=" * 70)

print(
    "\nGroups with conflicting pIC50:",
    len(collision_groups)
)

# ============================================================
# INVESTIGATE EVERY COLLISION GROUP
# ============================================================

sample_records = []
compound_records = []

for group_number, indices in enumerate(
    collision_groups, start=1
):

    reference_index = indices[0]

    reference_fp = X[reference_index, :2048].astype(
        np.uint8
    )

    candidate_ids = sorted(
        set(
            fingerprint_map.get(
                reference_fp.tobytes(), []
            )
        )
    )

    activities = [float(y[i]) for i in indices]

    activity_range = max(activities) - min(activities)

    group_label = f"GROUP_{group_number:03d}"

    for index in indices:

        if index < len(X_train):

            split = "TRAIN"
            model_row = index

        else:

            split = "TEST"
            model_row = index - len(X_train)

        sample_records.append({

            "collision_group": group_label,

            "split": split,

            "model_row": model_row,

            "pIC50": float(y[index]),

            "group_activity_range": activity_range,

            "number_of_samples": len(indices),

            "number_of_candidate_ids": len(candidate_ids),

            "candidate_ids": ";".join(candidate_ids)

        })

    for compound_id in candidate_ids:

        record = compound_lookup.get(
            compound_id, {}
        )

        compound_records.append({

            "collision_group": group_label,

            "candidate_id": compound_id,

            "candidate_pIC50": pic50_lookup.get(
                compound_id
            ),

            "ic50_nM": record.get("ic50"),

            "original_smiles": record.get("smiles"),

            "canonical_smiles": record.get(
                "smiles_canonicos"
            ),

            "data_source": record.get("data_source"),

            "limit_type": record.get("limit_type"),

            "PAINS": record.get("PAINS")

        })

# ============================================================
# SAVE OUTPUTS
# ============================================================

samples_df = pd.DataFrame(sample_records)

compounds_output_df = pd.DataFrame(
    compound_records
)

samples_file = os.path.join(
    OUTPUT_DIR,
    "FEATURE_COLLISION_SAMPLE_GROUPS.csv"
)

compounds_file = os.path.join(
    OUTPUT_DIR,
    "FEATURE_COLLISION_CANDIDATE_COMPOUNDS.csv"
)

samples_df.to_csv(
    samples_file,
    index=False
)

compounds_output_df.to_csv(
    compounds_file,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\nTotal conflicting feature groups:",
      len(collision_groups))

print("Total model samples in these groups:",
      samples_df.shape[0])

print("Total candidate compound records:",
      compounds_output_df.shape[0])

print("\nLargest collision groups:")

if not samples_df.empty:

    summary = (
        samples_df.groupby("collision_group")
        .agg(
            samples=("model_row", "count"),
            activity_range=("group_activity_range", "first"),
            candidate_ids=("candidate_ids", "first")
        )
        .sort_values("activity_range", ascending=False)
    )

    print(summary.head(20).to_string())

print("\nFiles saved:")
print(samples_file)
print(compounds_file)

print("\nInvestigation completed.")
