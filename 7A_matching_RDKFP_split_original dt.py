
import numpy as np
import pandas as pd

BASE = "/mnt/dados/PROJECT_TRAINING/sheida"

# Original molecular dataset
df = pd.read_csv(
    "/mnt/dados/PROJECT_TRAINING/sheida/data_approved_in_lipinski_exact_ic50.csv"
)

# Original model arrays
X_train = np.load(f"{BASE}/RAW_PLIP_RDK_X_train.npy")
X_test  = np.load(f"{BASE}/RAW_PLIP_RDK_X_test.npy")
y_train = np.load(f"{BASE}/RAW_PLIP_RDK_y_train.npy")
y_test  = np.load(f"{BASE}/RAW_PLIP_RDK_y_test.npy")

print("CSV compounds:", len(df))
print("Training samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])
print("Total model samples:", X_train.shape[0] + X_test.shape[0])

print("\nFeature dimensions:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("\nActivity dimensions:")
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
