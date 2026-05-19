"""

TICKET 2: Intelligent Data Slicing & Preprocessing

Purpose : Load PaySim safely, apply corrected feature set, slice to working
          dataset (100% fraud + 150k normal), preprocess, and save.

KEY DESIGN DECISIONS:
  1. Balance columns dropped per PaySim documentation (data leakage risk)
  2. isFlaggedFraud dropped (rule-based artifact, not a learned feature)
  3. nameOrig and nameDest RETAINED at this stage for graph edge construction
     in Ticket 4 — they will be dropped only after edges are built
  4. Chunked reading — never loads full 6.3M rows into memory at once
  5. StandardScaler fitted on normal rows only, then applied to all
     to prevent fraud statistics leaking into the scaler parameters

"""

import os
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

print("TICKET 2: Intelligent Data Slicing & Preprocessing")
print()

# Load the audit metadata from Ticket 1 which includes the total number of fraud and normal rows, and the distribution of transaction types. This information will guide the slicing strategy in the next steps.

print("\nLoading audit metadata from Ticket 1...\n")

META_PATH = os.path.join("outputs", "audit_meta.json")

if not os.path.exists(META_PATH):
    print("      audit_meta.json not found.")
    print("      Run ticket_01_ingest.py first.")
    raise SystemExit(1)

with open(META_PATH, "r") as f:
    meta = json.load(f)

PAYSIM_PATH  = meta["paysim_path"]
total_fraud  = meta["total_fraud"]
total_normal = meta["total_normal"]
type_counts  = meta["type_counts"]

print(f"  PaySim path    : {PAYSIM_PATH}")
print(f"  Total fraud    : {total_fraud:,}")
print(f"  Total normal   : {total_normal:,}")
print(f"  Target sample  : 150,000 normal rows + {total_fraud:,} fraud rows")
print()


# This block of code is to load the audit metadata from Ticket 1 which includes the total number of fraud and normal rows, and the distribution of transaction types. This information will guide the slicing strategy in the next steps.

print("Defining feature set...\n")

# Columns to load from CSV — I need identifier columns for graph construction
LOAD_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",       # Retained for edge construction in Ticket 4
    "nameDest",       # Retained for edge construction in Ticket 4
    "isFraud",
]

# DROPPED (not loaded at all):
#   oldbalanceOrg    — data leakage per PaySim docs
#   newbalanceOrig   — data leakage per PaySim docs
#   oldbalanceDest   — data leakage per PaySim docs
#   newbalanceDest   — data leakage per PaySim docs
#   isFlaggedFraud   — rule-based artifact, not a real feature

NUMERICAL_COLS = ["step", "amount"]
CATEGORICAL_COL = "type"
TARGET_COL = "isFraud"
ID_COLS = ["nameOrig", "nameDest"]  # Kept for Ticket 4, dropped from features later

print("  Feature columns loaded  :", LOAD_COLUMNS)
print("  Numerical (to scale)    :", NUMERICAL_COLS)
print("  Categorical (to encode) :", CATEGORICAL_COL)
print("  ID columns (graph only) :", ID_COLS)
print("  Target                  :", TARGET_COL)
print()
print("     Dropped (leakage/artifact):")
print("     oldbalanceOrg, newbalanceOrig,")
print("     oldbalanceDest, newbalanceDest, isFlaggedFraud")
print()


# This block of code performs the core slicing logic. It reads the PaySim dataset in chunks, separates fraud and normal transactions, keeps all fraud rows, and samples normal rows proportionally across chunks until it reaches the target of 150,000 normal rows. This approach is memory efficient and ensures that the normal sample is representative of the entire dataset.
print("Chunked slicing (memory safe)...\n")

CHUNK_SIZE      = 200_000
NORMAL_TARGET   = 150_000

fraud_chunks    = []
normal_chunks   = []
normal_collected = 0
chunk_count     = 0

# Sampling ratio — I will collect proportionally per chunk so the normal
# sample is spread across the full dataset, not just the first 150k rows
# This preserves diversity across all transaction types
SAMPLE_RATIO = NORMAL_TARGET / total_normal

for chunk in pd.read_csv(
    PAYSIM_PATH,
    usecols=LOAD_COLUMNS,
    chunksize=CHUNK_SIZE
):
    chunk_count += 1

    #  Separate fraud and normal transactions in the chunk
    fraud_chunk  = chunk[chunk[TARGET_COL] == 1].copy()
    normal_chunk = chunk[chunk[TARGET_COL] == 0].copy()

    #  Keep ALL fraud rows
    if len(fraud_chunk) > 0:
        fraud_chunks.append(fraud_chunk)

    #  Proportionally sample normal rows until we reach the target
    if normal_collected < NORMAL_TARGET and len(normal_chunk) > 0:
        remaining   = NORMAL_TARGET - normal_collected
        sample_size = min(remaining, max(1, int(len(normal_chunk) * SAMPLE_RATIO)))
        sampled     = normal_chunk.sample(
            n=min(sample_size, len(normal_chunk)),
            random_state=42
        )
        normal_chunks.append(sampled)
        normal_collected += len(sampled)

    if chunk_count % 3 == 0:
        print(f"    Chunk {chunk_count:>2} | "
              f"Fraud collected: {sum(len(c) for c in fraud_chunks):>5,} | "
              f"Normal collected: {normal_collected:>7,}")

print(f"\n  Slicing complete.")
print(f"  Total fraud rows collected : {sum(len(c) for c in fraud_chunks):,}")
print(f"  Total normal rows collected: {normal_collected:,}\n")


# Here I will be building the working dataset by concatenating the collected fraud and normal chunks, shuffling the combined dataset, and performing some basic sanity checks.
# This is a crucial step to ensure that the dataset is ready for preprocessing and model training in Ticket 2.


print("[STEP 4] Building working dataset...\n")

fraud_df  = pd.concat(fraud_chunks,  ignore_index=True)
normal_df = pd.concat(normal_chunks, ignore_index=True)

# Trim normal to exact target in case of minor overshoot
normal_df = normal_df.sample(
    n=min(NORMAL_TARGET, len(normal_df)),
    random_state=42
).reset_index(drop=True)

working_df = pd.concat([fraud_df, normal_df], ignore_index=True)

# Shuffle the combined dataset
working_df = working_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"  Working dataset shape : {working_df.shape}")
print(f"  Fraud rows            : {working_df[TARGET_COL].sum():,}")
print(f"  Normal rows           : {(working_df[TARGET_COL]==0).sum():,}")
print(f"  Imbalance ratio       : "
      f"{(working_df[TARGET_COL]==0).sum() / working_df[TARGET_COL].sum():.1f}:1")
print()

# Verify no missing values
missing = working_df.isnull().sum()
if missing.any():
    print("  Missing values detected!")
    print(missing[missing > 0])
else:
    print("  No missing values")
print()


# Hot encoding the transaction type column. This is necessary because machine learning models typically require numerical input, and the 'type' column is categorical.
# I will use one-hot encoding to create binary columns for each transaction type, which allows the model to learn separate weights for each type without imposing an ordinal relationship.


print("One-hot encoding transaction type...\n")

# Get dummies — drop_first=False so all types are explicit for the examiner
type_dummies = pd.get_dummies(
    working_df[CATEGORICAL_COL],
    prefix="type",
    drop_first=False,
    dtype=float
)

working_df = pd.concat(
    [working_df.drop(columns=[CATEGORICAL_COL]), type_dummies],
    axis=1
)

encoded_type_cols = list(type_dummies.columns)
print(f"  Encoded columns : {encoded_type_cols}")
print(f"  Dataset shape after encoding : {working_df.shape}")
print()


# This block of code is to validate that the PaySim dataset contains all the expected columns and to display a sample of the data. 
# This is an important step to ensure that the dataset is structured as expected before moving on to preprocessing and model training in Ticket 2.

print("[STEP 6] Scaling numerical columns...\n")

# IMPORTANT: Fit scaler on NORMAL rows only
# Prevents fraud-specific statistics from influencing the scale parameters
normal_mask = working_df[TARGET_COL] == 0

scaler = StandardScaler()
scaler.fit(working_df.loc[normal_mask, NUMERICAL_COLS])

# Apply to ALL rows
working_df[NUMERICAL_COLS] = scaler.transform(working_df[NUMERICAL_COLS])

print(f"  Scaler fitted on {normal_mask.sum():,} normal rows only")
print(f"  Applied to all {len(working_df):,} rows")
print()
for col in NUMERICAL_COLS:
    print(f"  {col:<10} | mean: {working_df[col].mean():>8.4f} | "
          f"std: {working_df[col].std():>8.4f}")
print()


# This block of code provides a final summary of the dataset after slicing and preprocessing. It lists the final feature columns that will be used for modeling, the ID columns that will be retained for graph construction in Ticket 4, and the target column. 
# It also confirms the final shape of the working dataset. This summary serves as a checkpoint before saving the outputs and moving on to Ticket 3.

print("Final dataset column summary...\n")

feature_cols = (
    NUMERICAL_COLS +
    encoded_type_cols
)
# Note: nameOrig, nameDest, isFraud also in df but not model features

print(f"  Model feature columns ({len(feature_cols)}):")
for col in feature_cols:
    print(f"    → {col}")
print()
print(f"  Retained for graph construction : {ID_COLS}")
print(f"  Target column                   : {TARGET_COL}")
print()
print(f"  Final working_df columns: {list(working_df.columns)}")
print()


# Saving Outputd and Metadata for Ticket 2

print("Saving outputs...\n")

os.makedirs("outputs", exist_ok=True)

# Save working dataset
WORKING_DF_PATH = os.path.join("outputs", "sliced_dataset.pkl")
with open(WORKING_DF_PATH, "wb") as f:
    pickle.dump(working_df, f)
print(f"  Working dataset saved  → {WORKING_DF_PATH}")

# Save scaler for use in evaluation
SCALER_PATH = os.path.join("outputs", "scaler.pkl")
with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)
print(f"  Scaler saved           → {SCALER_PATH}")

# Save feature column list for downstream tickets
slice_meta = {
    "feature_cols"      : feature_cols,
    "numerical_cols"    : NUMERICAL_COLS,
    "encoded_type_cols" : encoded_type_cols,
    "id_cols"           : ID_COLS,
    "target_col"        : TARGET_COL,
    "total_rows"        : len(working_df),
    "total_fraud"       : int(working_df[TARGET_COL].sum()),
    "total_normal"      : int((working_df[TARGET_COL] == 0).sum()),
}

SLICE_META_PATH = os.path.join("outputs", "slice_meta.json")
with open(SLICE_META_PATH, "w") as f:
    json.dump(slice_meta, f, indent=2)
print(f"   Slice metadata saved   → {SLICE_META_PATH}")

print()

print("  TICKET 2 COMPLETE !")
print(f"  Working dataset : {len(working_df):,} rows | "
      f"{working_df[TARGET_COL].sum():,} fraud | "
      f"{(working_df[TARGET_COL]==0).sum():,} normal")

