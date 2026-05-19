"""
=============================================================================
TICKET 1: Environment Validation & Data Ingestion
=============================================================================
Project : Fraud Detection in Mobile Banking Using Federated Graph Neural Networks
Author  : FYP Prototype
Purpose : Validate all dependencies are correctly installed and importable,
          then perform a safe, memory-efficient load of the raw PaySim dataset.
=============================================================================
"""

import sys
import importlib
import warnings
warnings.filterwarnings("ignore")


# The following block of code is for checking my dependencies and their versions. 

REQUIRED_PACKAGES = {
    "pandas":           "pandas",
    "numpy":            "numpy",
    "sklearn":          "scikit-learn",
    "torch":            "torch",
    "torch_geometric":  "torch-geometric (PyG)",
    "opacus":           "opacus",
    "mlflow":           "mlflow",
}


print("TICKET 1: Environment Validation & Data Ingestion")
print("=" * 60)
print("\n[STEP 1] Validating dependencies...\n")

all_ok = True
for module_name, display_name in REQUIRED_PACKAGES.items():
    try:
        mod = importlib.import_module(module_name)
        version = getattr(mod, "__version__", "version unknown")
        print(f" {display_name:<35} version: {version}")
    except ImportError:
        print(f" {display_name:<35} NOT FOUND")
        all_ok = False

if not all_ok:
    print("\n  One or more dependencies missing. Fix before proceeding.")
    sys.exit(1)

print("\n  All dependencies validated successfully.\n")


# This is to check the compatibility of my device whether I am using GPU or my CPU for PyTorch 

import torch

print("[STEP 2] PyTorch hardware check...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Device selected : {device.upper()}")
if device == "cpu":
    print("  ⚠️  No GPU detected. Training will run on CPU.")
    print("     This is fine for a prototype.\n")


# This is for validating the sub-modules of PyG and Opacus that I will be using in my project.

print("[STEP 3] Validating PyG and Opacus sub-modules...\n")

try:
    from torch_geometric.data import Data
    from torch_geometric.loader import NeighborLoader
    from torch_geometric.nn import RGCNConv
    print("  torch_geometric.data.Data             OK")
    print("  torch_geometric.loader.NeighborLoader OK")
    print("  torch_geometric.nn.RGCNConv           OK")
except ImportError as e:
    print(f"  PyG sub-module failed: {e}")
    sys.exit(1)

try:
    from opacus import PrivacyEngine
    from opacus.validators import ModuleValidator
    print("  opacus.PrivacyEngine                  OK")
    print("  opacus.validators.ModuleValidator     OK")
except ImportError as e:
    print(f" Opacus sub-module failed: {e}")
    sys.exit(1)

try:
    import mlflow
    print(" mlflow                                OK")
except ImportError as e:
    print(f" mlflow failed: {e}")
    sys.exit(1)

print()


# This is the main part of the code where I will be performing a memory-efficient audit of the PaySim dataset by reading it in chunks. 
# This allows me to get insights into the data without loading the entire dataset into memory at once, which is crucial for large datasets.

print("[STEP 4] Dataset audit (chunked read — memory safe)...\n")

import pandas as pd
import numpy as np
import os
import json


PAYSIM_PATH = r"data/PS_20174392719_1491204439457_log.csv"

AUDIT_COLUMNS = ["isFraud", "type", "amount"]

if not os.path.exists(PAYSIM_PATH):
    print(f"  PaySim file not found at: '{PAYSIM_PATH}'")
    print("  Update PAYSIM_PATH to the correct location.")
    sys.exit(1)

print(f"  File found : {PAYSIM_PATH}")
print(f"  File size  : {os.path.getsize(PAYSIM_PATH) / (1024**2):.1f} MB")
print("  Auditing in chunks (30-90 seconds)...\n")

CHUNK_SIZE  = 200_000
total_rows  = 0
total_fraud = 0
total_normal = 0
type_counts  = {}
chunk_count  = 0

for chunk in pd.read_csv(PAYSIM_PATH, usecols=AUDIT_COLUMNS, chunksize=CHUNK_SIZE):
    chunk_count  += 1
    total_rows   += len(chunk)
    total_fraud  += int(chunk["isFraud"].sum())
    total_normal += int((chunk["isFraud"] == 0).sum())

    for tx_type, count in chunk["type"].value_counts().items():
        type_counts[tx_type] = type_counts.get(tx_type, 0) + int(count)

    if chunk_count % 3 == 0:
        print(f"    Processed {total_rows:>9,} rows...")

print(f"    Processed {total_rows:>9,} rows — done.\n")


# This is to print out the audit report which includes the total number of rows, the number of fraudulent and normal transactions, the distribution of transaction types, and a plan for the working dataset that will be used in Ticket 2.


print("  DATASET AUDIT REPORT")
print("=" * 60)
print(f"  Total rows         : {total_rows:>10,}")
print(f"  Fraudulent rows    : {total_fraud:>10,}  ({100*total_fraud/total_rows:.4f}%)")
print(f"  Normal rows        : {total_normal:>10,}  ({100*total_normal/total_rows:.4f}%)")
print()
print("  Transaction type distribution:")
for tx_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
    print(f"    {tx_type:<15} {count:>10,}")

print()
print("  Planned working dataset (Ticket 2):")
print(f"    Fraud  (100%)  : {total_fraud:>10,} rows")
print(f"    Normal (sample):    150,000 rows")
print(f"    Total working  :    {total_fraud + 150_000:>7,} rows")
print()


# This is to validate that the PaySim dataset contains all the expected columns and to display a sample of the data. This is an important step to ensure that the dataset is structured as expected before moving on to preprocessing and model training in Ticket 2.

print("[STEP 5] Validating full column schema...\n")

EXPECTED_COLUMNS = [
    "step", "amount"
] # plus one-hot encoded "type" columns 

TARGET = "isFraud"

sample_df   = pd.read_csv(PAYSIM_PATH, nrows=5)
actual_cols = list(sample_df.columns)
missing     = [c for c in EXPECTED_COLUMNS if c not in actual_cols]

if missing:
    print(f" Missing columns: {missing}")
    sys.exit(1)

print("All expected columns present")
print()
print("  Sample (5 rows):")
print(sample_df[EXPECTED_COLUMNS].to_string(index=False))
print()


# Next block of my code saves Audit Metadata for Ticket 2
os.makedirs("outputs", exist_ok=True)

audit_meta = {
    "total_rows":   total_rows,
    "total_fraud":  total_fraud,
    "total_normal": total_normal,
    "type_counts":  type_counts,
    "paysim_path":  PAYSIM_PATH,
    "device":       device,
}

META_PATH = os.path.join("outputs", "audit_meta.json")
with open(META_PATH, "w") as f:
    json.dump(audit_meta, f, indent=2)

print(f" Audit metadata saved to '{META_PATH}'")
print()
print("  TICKET 1 COMPLETE")
