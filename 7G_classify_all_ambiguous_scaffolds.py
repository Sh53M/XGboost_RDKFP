
import os
import numpy as np
import pandas as pd
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

# ============================================================
# PATHS
# ============================================================

BASE_DIR = "/mnt/dados/PROJECT_TRAINING/sheida"

TRAIN_X = os.path.join(BASE_DIR, "RAW_PLIP_RDK_X_train.npy")
TEST_X  = os.path.join(BASE_DIR, "RAW_PLIP_RDK_X_test.npy")

TRAIN_Y = os.path.join(BASE_DIR, "RAW_PLIP_RDK_y_train.npy")
TEST_Y  = os.path.join(BASE_DIR, "RAW_PLIP_RDK_y_test.npy")

RDK_FILE = os.path.join(BASE_DIR, "RDK_fingerprints.csv")
PIC50_FILE = os.path.join(BASE_DIR, "pIC50_values.csv")

COMPOUNDS_FILE = os.path.join(
    BASE_DIR,
    "data_approved_in_lipinski_exact_ic50.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "SCAFFOLD_VALIDATION")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "ALL_7167_MODEL_SAMPLES_SCAFFOLD_AUDIT.csv"
)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading datasets...")

X_train = np.load(TRAIN_X)
X_test = np.load(TEST_X)

y_train = np.load(TRAIN_Y)
y_test = np.load(TEST_Y)

rdk_df = pd.read_csv(RDK_FILE)
pic50_df = pd.read_csv(PIC50_FILE)
compounds_df = pd.read_csv(COMPOUNDS_FILE)

print("\n===== DATA DIMENSIONS =====")
print("Training X:", X_train.shape)
print("Test X:", X_test.shape)
print("Training y:", y_train.shape)
print("Test y:", y_test.shape)
print("RDK fingerprints:", rdk_df.shape)
print("pIC50 records:", pic50_df.shape)
print("Curated compounds:", compounds_df.shape)

# ============================================================
# IDENTIFY FINGERPRINT COLUMNS
# ============================================================

fingerprint_columns = [
    f"RDK_{i}" for i in range(2048)
]

missing_columns = [
    col for col in fingerprint_columns
    if col not in rdk_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing fingerprint columns: {missing_columns[:10]}"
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


rdk_df["normalized_id"] = rdk_df["id"].apply(normalize_id)
pic50_df["normalized_id"] = pic50_df["id"].apply(normalize_id)
compounds_df["normalized_id"] = compounds_df["Name"].apply(normalize_id)

# ============================================================
# BUILD FINGERPRINT -> CANDIDATE ID MAPPING
# ============================================================

print("\nBuilding fingerprint mapping...")

fingerprint_map = defaultdict(list)

for _, row in rdk_df.iterrows():

    fp = row[fingerprint_columns].to_numpy(dtype=np.uint8)

    fp_key = fp.tobytes()

    fingerprint_map[fp_key].append(row["normalized_id"])

# ============================================================
# BUILD ID -> PIC50 MAPPING
# ============================================================

pic50_map = {}

for _, row in pic50_df.iterrows():

    compound_id = row["normalized_id"]

    if compound_id is not None:
        pic50_map[compound_id] = float(row["pIC50"])

# ============================================================
# BUILD ID -> CANONICAL SMILES MAPPING
# ============================================================

compound_map = {}

for _, row in compounds_df.iterrows():

    compound_id = row["normalized_id"]

    if compound_id is not None:
        compound_map[compound_id] = row["smiles_canonicos"]

# ============================================================
# CALCULATE STEREOCHEMISTRY-INDEPENDENT MURCKO SCAFFOLD
# ============================================================

scaffold_cache = {}

def calculate_scaffold(compound_id):

    if compound_id in scaffold_cache:
        return scaffold_cache[compound_id]

    smiles = compound_map.get(compound_id)

    if pd.isna(smiles) or smiles is None:
        result = "MISSING_SMILES"

    else:

        mol = Chem.MolFromSmiles(str(smiles))

        if mol is None:
            result = "INVALID_SMILES"

        else:

            scaffold = MurckoScaffold.GetScaffoldForMol(mol)

            # Remove stereochemical information
            Chem.RemoveStereochemistry(scaffold)

            if scaffold.GetNumAtoms() == 0:
                result = "ACYCLIC"

            else:
                result = Chem.MolToSmiles(
                    scaffold,
                    canonical=True,
                    isomericSmiles=False
                )

    scaffold_cache[compound_id] = result

    return result

# ============================================================
# ANALYZE ONE DATASET
# ============================================================

def analyze_dataset(X, y, dataset_name):

    results = []

    for index, (features, activity) in enumerate(zip(X, y)):

        # First 2048 features correspond to RDK fingerprints
        fingerprint = np.asarray(
            features[:2048],
            dtype=np.uint8
        )

        fp_key = fingerprint.tobytes()

        fingerprint_candidates = fingerprint_map.get(
            fp_key, []
        )

        # Retain candidates with matching pIC50
        matching_candidates = []

        for compound_id in fingerprint_candidates:

            candidate_pic50 = pic50_map.get(compound_id)

            if candidate_pic50 is not None:

                if np.isclose(
                    candidate_pic50,
                    float(activity),
                    atol=1e-4,
                    rtol=0
                ):
                    matching_candidates.append(compound_id)

        matching_candidates = sorted(
            set(matching_candidates)
        )

        candidate_scaffolds = {}

        for compound_id in matching_candidates:

            candidate_scaffolds[compound_id] = (
                calculate_scaffold(compound_id)
            )

        scaffold_values = list(
            candidate_scaffolds.values()
        )

        valid_scaffolds = [
            scaffold for scaffold in scaffold_values
            if scaffold not in [
                "MISSING_SMILES",
                "INVALID_SMILES"
            ]
        ]

        unique_valid_scaffolds = sorted(
            set(valid_scaffolds)
        )

        # ----------------------------------------------------
        # CLASSIFICATION
        # ----------------------------------------------------

        if len(matching_candidates) == 0:

            status = "NO_MATCHING_CANDIDATE"
            common_scaffold = None

        elif any(
            scaffold == "MISSING_SMILES"
            for scaffold in scaffold_values
        ):

            status = "MISSING_SMILES"
            common_scaffold = None

        elif any(
            scaffold == "INVALID_SMILES"
            for scaffold in scaffold_values
        ):

            status = "INVALID_SMILES"
            common_scaffold = None

        elif len(matching_candidates) == 1:

            status = "UNIQUE_ID"
            common_scaffold = scaffold_values[0]

        elif len(unique_valid_scaffolds) == 1:

            status = "AMBIGUOUS_SAME_SCAFFOLD"
            common_scaffold = unique_valid_scaffolds[0]

        else:

            status = "AMBIGUOUS_DIFFERENT_SCAFFOLDS"
            common_scaffold = None

        results.append({

            "dataset": dataset_name,

            "model_row_index": index,

            "pIC50": float(activity),

            "number_of_candidates": len(
                matching_candidates
            ),

            "candidate_ids": ";".join(
                matching_candidates
            ),

            "candidate_scaffolds": " || ".join(
                f"{cid}:{candidate_scaffolds[cid]}"
                for cid in matching_candidates
            ),

            "number_of_unique_scaffolds": len(
                unique_valid_scaffolds
            ),

            "mapping_status": status,

            "common_scaffold": common_scaffold

        })

        if (index + 1) % 500 == 0:

            print(
                f"{dataset_name}: "
                f"{index + 1}/{len(X)} samples analyzed"
            )

    return results

# ============================================================
# RUN ANALYSIS
# ============================================================

print("\nAnalyzing training samples...")

train_results = analyze_dataset(
    X_train,
    y_train,
    "TRAIN"
)

print("\nAnalyzing test samples...")

test_results = analyze_dataset(
    X_test,
    y_test,
    "TEST"
)

# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(
    train_results + test_results
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL SCAFFOLD MAPPING SUMMARY")
print("=" * 65)

print("\nTotal model samples:", len(results_df))

print("\nMapping status:")

print(
    results_df["mapping_status"]
    .value_counts(dropna=False)
    .to_string()
)

print("\n===== TRAINING SET =====")

print(
    results_df[
        results_df["dataset"] == "TRAIN"
    ]["mapping_status"]
    .value_counts()
    .to_string()
)

print("\n===== TEST SET =====")

print(
    results_df[
        results_df["dataset"] == "TEST"
    ]["mapping_status"]
    .value_counts()
    .to_string()
)

print("\n===== SCAFFOLD ASSIGNMENT =====")

assignable = results_df[
    results_df["common_scaffold"].notna()
]

print(
    "Samples with an assignable scaffold:",
    len(assignable)
)

print(
    "Unique assigned scaffolds:",
    assignable["common_scaffold"].nunique()
)

print(
    "\nSamples with unresolved scaffold identity:",
    results_df["common_scaffold"].isna().sum()
)

print("\nOutput saved to:")
print(OUTPUT_FILE)

print("\nAnalysis completed.")
