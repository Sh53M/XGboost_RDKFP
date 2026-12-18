
import pandas as pd

BASE = "/mnt/dados/PROJECT_TRAINING/sheida"

df = pd.read_csv(
    f"{BASE}/data_approved_in_lipinski_exact_ic50.csv"
)

# Candidate IDs from the ambiguous fingerprint matches
candidate_ids = [
    639619, 639623, 639627, 639631,
    414983, 414984,
    399639, 399652,
    639056, 639060,
    639479, 939457,
    843904, 1058004,
    991996, 1285042,
    649158, 649160,
    352714, 521642,
    1026176, 1026232,
    1202957, 51495471,
    843916, 1058016,
    587092, 975145,
    454068, 829597,
    648902, 649214,
    639603, 639607,
    639591, 639595
]

# Normalize IDs to strings for reliable matching
df["Name"] = df["Name"].astype(str)
candidate_ids = [str(x) for x in candidate_ids]

subset = df[df["Name"].isin(candidate_ids)].copy()

print("===== CANDIDATE STRUCTURES =====")

print(
    subset[
        ["Name", "smiles", "smiles_canonicos", "ic50"]
    ]
    .sort_values("Name")
    .to_string(index=False)
)

print("\n===== CANONICAL STRUCTURE GROUPS =====")

for canonical, group in subset.groupby("smiles_canonicos"):

    if len(group) > 1:

        print("\nIDs:", group["Name"].tolist())
        print("Canonical SMILES:", canonical)
        print("Original SMILES:", group["smiles"].tolist())

print("\n===== SUMMARY =====")

print("Candidate IDs requested:", len(candidate_ids))
print("Candidate records found:", len(subset))
print("Unique canonical structures:", subset["smiles_canonicos"].nunique())
print("Duplicate canonical structures:",
      subset["smiles_canonicos"].duplicated().sum())
