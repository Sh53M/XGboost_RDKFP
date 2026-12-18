
import os
import numpy as np
import pandas as pd

BASE = "/mnt/dados/PROJECT_TRAINING/sheida"
AUDIT = os.path.join(
    BASE, "SCAFFOLD_VALIDATION",
    "ALL_7167_MODEL_SAMPLES_SCAFFOLD_AUDIT.csv"
)

df = pd.read_csv(AUDIT)

X_train = np.load(os.path.join(BASE, "RAW_PLIP_RDK_X_train.npy"))
X_test  = np.load(os.path.join(BASE, "RAW_PLIP_RDK_X_test.npy"))

y_train = np.load(os.path.join(BASE, "RAW_PLIP_RDK_y_train.npy"))
y_test  = np.load(os.path.join(BASE, "RAW_PLIP_RDK_y_test.npy"))

print("\n===== ROW ALIGNMENT =====")

for dataset, X, y in [
    ("TRAIN", X_train, y_train),
    ("TEST", X_test, y_test)
]:
    sub = df[df["dataset"] == dataset].copy()
    sub = sub.sort_values("model_row_index")

    print(f"\n{dataset}")
    print("Audit rows:", len(sub))
    print("Feature rows:", len(X))
    print("Activity rows:", len(y))
    print("Index range:",
          sub["model_row_index"].min(),
          "to",
          sub["model_row_index"].max())
    print("Unique indices:", sub["model_row_index"].nunique())

    aligned = np.allclose(
        sub["pIC50"].to_numpy(),
        y,
        rtol=0,
        atol=1e-6,
        equal_nan=True
    )
    print("pIC50 alignment:", aligned)

print("\n===== SCAFFOLD ASSIGNMENT =====")
print(df["mapping_status"].value_counts(dropna=False))

print("\nUnique scaffold assignments:",
      df["common_scaffold"].nunique(dropna=True))

print("Missing scaffold assignments:",
      df["common_scaffold"].isna().sum())

print("Empty scaffold assignments:",
      (df["common_scaffold"].fillna("").str.strip() == "").sum())

print("\n===== SCAFFOLD GROUP SIZES =====")
print(
    df.groupby("common_scaffold", dropna=False)
      .size()
      .sort_values(ascending=False)
      .head(15)
      .to_string()
)
