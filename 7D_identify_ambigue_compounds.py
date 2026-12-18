
import numpy as np
import pandas as pd

BASE = "/mnt/dados/PROJECT_TRAINING/sheida"

rdk = pd.read_csv(f"{BASE}/RDK_fingerprints.csv")
pic50 = pd.read_csv(f"{BASE}/pIC50_values.csv")

X_train = np.load(f"{BASE}/RAW_PLIP_RDK_X_train.npy")
X_test = np.load(f"{BASE}/RAW_PLIP_RDK_X_test.npy")

y_train = np.load(f"{BASE}/RAW_PLIP_RDK_y_train.npy")
y_test = np.load(f"{BASE}/RAW_PLIP_RDK_y_test.npy")

rdk_cols = [f"RDK_{i}" for i in range(2048)]

# Build fingerprint-to-ID mapping
fingerprint_map = {}

for _, row in rdk.iterrows():
    fp = np.asarray(row[rdk_cols], dtype=np.uint8).tobytes()
    fingerprint_map.setdefault(fp, []).append(row["id"])

id_to_activity = dict(zip(pic50["id"], pic50["pIC50"]))

def inspect_ambiguous(X, y, dataset_name):

    print(f"\n===== {dataset_name} =====")

    count = 0

    for i, (features, activity) in enumerate(zip(X, y)):

        fp = np.asarray(features[:2048], dtype=np.uint8).tobytes()
        candidates = fingerprint_map.get(fp, [])

        valid = [
            compound_id for compound_id in candidates
            if compound_id in id_to_activity
            and np.isclose(
                id_to_activity[compound_id],
                activity,
                atol=1e-4
            )
        ]

        if len(valid) > 1:

            count += 1

            print(
                f"Model row: {i} | "
                f"pIC50: {activity:.6f} | "
                f"Candidate IDs: {valid}"
            )

            if count >= 10:
                print("Only the first 10 ambiguous cases shown.")
                break

    print(f"Ambiguous examples displayed: {count}")

inspect_ambiguous(X_train, y_train, "TRAINING")
inspect_ambiguous(X_test, y_test, "TEST")
