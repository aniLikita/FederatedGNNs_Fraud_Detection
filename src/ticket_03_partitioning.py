"""
TICKET 3: Non-IID Partitioning by Account Groups

Purpose : Partition the working dataset into 4 Non-IID client DataFrames.

KEY DESIGN DECISIONS:
  1. Grouping by nameOrig ensures all transactions from the same originating
     account are assigned to the same client — preserving local graph edges
     that will be built in Ticket 4
  2. Non-IID skew is applied by transaction type to simulate heterogeneous
     real-world federated participants
  3. Fraud rows follow their account group — we do NOT force-balance fraud
     across clients, as uneven fraud distribution is realistic and is the
     core Non-IID challenge this architecture must handle
  4. Per PaySim: fraud only exists in CASH_OUT and TRANSFER — Clients 3
     and 4 will have near-zero local fraud, which is intentional and
     academically meaningful (tests FedAvg knowledge transfer)

"""

import os
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np


print("TICKET 3: Non-IID Partitioning by Account Groups")


# Load Working Dataset and Metadata


print("\n[STEP 1] Loading working dataset from Ticket 2...\n")

WORKING_DF_PATH = os.path.join("outputs", "sliced_dataset.pkl")
SLICE_META_PATH = os.path.join("outputs", "slice_meta.json")

if not os.path.exists(WORKING_DF_PATH):
    print("      sliced_dataset.pkl not found.")
    print("      Run ticket_02_slicing.py first.")
    raise SystemExit(1)

with open(WORKING_DF_PATH, "rb") as f:
    working_df = pickle.load(f)

with open(SLICE_META_PATH, "r") as f:
    slice_meta = json.load(f)

print(f"  Dataset loaded  : {working_df.shape}")
print(f"  Columns         : {list(working_df.columns)}")
print(f"  Fraud rows      : {working_df['isFraud'].sum():,}")
print(f"  Normal rows     : {(working_df['isFraud']==0).sum():,}")
print()


# Reconstructing the Transaction Type From One-Hot Columns

print("[STEP 2] Reconstructing transaction type for partitioning...\n")

# The type column was one-hot encoded in Ticket 2
# We reconstruct it here purely for partitioning logic, just used to assign accounts to clients. And then dropped before saving client DataFrames.


type_cols = [c for c in working_df.columns if c.startswith("type_")]
print(f"  One-hot type columns found: {type_cols}")

# Reconstruct original type label per row
working_df["_type"] = working_df[type_cols].idxmax(axis=1).str.replace("type_", "")
print(f"  Reconstructed type distribution:")
print(working_df["_type"].value_counts().to_string())
print()


# Grouping accounts by dominant Transaction Type

print("[STEP 3] Grouping accounts by dominant transaction type...\n")

# For each unique nameOrig account, determine its dominant transaction type
# This ensures account-level locality is preserved when assigning to clients

account_type_df = (
    working_df.groupby("nameOrig")["_type"]
    .agg(lambda x: x.value_counts().index[0])  # dominant type per account
    .reset_index()
    .rename(columns={"_type": "dominant_type"})
)

print(f"  Total unique accounts : {len(account_type_df):,}")
print()
print("  Account distribution by dominant type:")
type_dist = account_type_df["dominant_type"].value_counts()
for t, c in type_dist.items():
    print(f"    {t:<15} {c:>6,} accounts")
print()


# Assignment of Non-IID Client to preserve account-level locality

print("[STEP 4] Assigning accounts to clients (Non-IID skew)...\n")

# Client skew design (per architectural requirements):
#   Client 1 → CASH_OUT heavy   (contains fraud)
#   Client 2 → TRANSFER heavy   (contains fraud)
#   Client 3 → PAYMENT heavy    (structurally fraud-free)
#   Client 4 → CASH_IN + DEBIT  (structurally fraud-free)

# Skew parameters — what % of each type goes to its "home" client
# Remaining accounts of each type are distributed across other clients
# to ensure no client is completely empty of any type

SKEW_RATIO    = 0.70   # 70% of dominant type goes to home client
RANDOM_STATE  = 42

np.random.seed(RANDOM_STATE)

# Initialise assignment dictionary: nameOrig → client_id
account_assignments = {}

def assign_accounts(accounts, home_client, other_clients, skew=SKEW_RATIO):
    """
    Assign a list of accounts to clients.
    skew% go to home_client, remainder distributed evenly to other_clients.
    """
    accounts  = list(accounts)
    np.random.shuffle(accounts)
    n_home    = int(len(accounts) * skew)
    home_accs = accounts[:n_home]
    rest_accs = accounts[n_home:]

    for acc in home_accs:
        account_assignments[acc] = home_client

    # Distribute remainder round-robin across other clients
    for i, acc in enumerate(rest_accs):
        account_assignments[acc] = other_clients[i % len(other_clients)]

# --- Client 1: CASH_OUT heavy ---
cashout_accounts = account_type_df[
    account_type_df["dominant_type"] == "CASH_OUT"
]["nameOrig"].tolist()
assign_accounts(cashout_accounts, home_client=1, other_clients=[2, 3, 4])

# --- Client 2: TRANSFER heavy ---
transfer_accounts = account_type_df[
    account_type_df["dominant_type"] == "TRANSFER"
]["nameOrig"].tolist()
assign_accounts(transfer_accounts, home_client=2, other_clients=[1, 3, 4])

# --- Client 3: PAYMENT heavy ---
payment_accounts = account_type_df[
    account_type_df["dominant_type"] == "PAYMENT"
]["nameOrig"].tolist()
assign_accounts(payment_accounts, home_client=3, other_clients=[1, 2, 4])

# --- Client 4: CASH_IN + DEBIT heavy ---
cashin_debit_accounts = account_type_df[
    account_type_df["dominant_type"].isin(["CASH_IN", "DEBIT"])
]["nameOrig"].tolist()
assign_accounts(cashin_debit_accounts, home_client=4, other_clients=[1, 2, 3])

print(f"  Total accounts assigned : {len(account_assignments):,}")
assigned_dist = pd.Series(account_assignments.values()).value_counts().sort_index()
for client_id, count in assigned_dist.items():
    print(f"    Client {client_id} : {count:,} accounts")
print()


# This section is to build Client DataFrames after partitioning logic is applied. The "_type" column is only used for partitioning and will be dropped before saving client DataFrames.

print("[STEP 5] Building client DataFrames...\n")

# Map each row to its client via nameOrig
working_df["_client"] = working_df["nameOrig"].map(account_assignments)

# Drop the temporary type reconstruction column
working_df = working_df.drop(columns=["_type"])

# Build individual client DataFrames
client_dfs = {}
for client_id in [1, 2, 3, 4]:
    client_df = working_df[
        working_df["_client"] == client_id
    ].drop(columns=["_client"]).reset_index(drop=True)
    client_dfs[client_id] = client_df


# Partition Report

print("[STEP 6] Partition report...\n")

print(f"  {'Client':<10} {'Rows':>8} {'Fraud':>8} {'Normal':>8} "
      f"{'Fraud%':>8} {'Dominant Type':<15}")
print("  " + "-" * 65)

for client_id in [1, 2, 3, 4]:
    df          = client_dfs[client_id]
    n_fraud     = int(df["isFraud"].sum())
    n_normal    = int((df["isFraud"] == 0).sum())
    fraud_pct   = 100 * n_fraud / len(df) if len(df) > 0 else 0

    # Find dominant type from one-hot columns
    type_sums   = df[type_cols].sum()
    dom_type    = type_sums.idxmax().replace("type_", "")

    print(f"  Client {client_id:<4} {len(df):>8,} {n_fraud:>8,} "
          f"{n_normal:>8,} {fraud_pct:>7.2f}% {dom_type:<15}")

print()

# Academic note about clients 3 and 4
print("  📌 ACADEMIC NOTE FOR YOUR REPORT:")
print("     Clients 3 and 4 show near-zero local fraud.")
print("     This is expected — PAYMENT, CASH_IN, DEBIT are")
print("     structurally fraud-free in PaySim by design.")
print("     Their improvement after FedAvg rounds is your")
print("     key federated learning finding.")
print()


# Non-IID Verification — Type Distribution Per Client

print("[STEP 7] Non-IID verification — type distribution per client...\n")

print(f"  {'Type':<15} {'Client1':>10} {'Client2':>10} "
      f"{'Client3':>10} {'Client4':>10}")
print("  " + "-" * 60)

for tc in type_cols:
    type_name = tc.replace("type_", "")
    counts = []
    for client_id in [1, 2, 3, 4]:
        df    = client_dfs[client_id]
        count = int(df[tc].sum())
        counts.append(f"{count:>10,}")
    print(f"  {type_name:<15} {''.join(counts)}")

print()
print("  ✅ Non-IID skew confirmed if each client shows")
print("     a dominant transaction type column.")
print()

# =============================================================================
# SECTION 8: Save Client DataFrames
# =============================================================================

print("[STEP 8] Saving client DataFrames...\n")

os.makedirs("outputs", exist_ok=True)

for client_id in [1, 2, 3, 4]:
    path = os.path.join("outputs", f"client_{client_id}.pkl")
    with open(path, "wb") as f:
        pickle.dump(client_dfs[client_id], f)
    print(f"  ✅  Client {client_id} saved → {path} "
          f"({len(client_dfs[client_id]):,} rows)")

# Save partition metadata
partition_meta = {
    "n_clients"     : 4,
    "skew_ratio"    : SKEW_RATIO,
    "random_state"  : RANDOM_STATE,
    "type_cols"     : type_cols,
    "client_sizes"  : {
        str(cid): len(client_dfs[cid]) for cid in [1, 2, 3, 4]
    },
    "client_fraud"  : {
        str(cid): int(client_dfs[cid]["isFraud"].sum()) for cid in [1, 2, 3, 4]
    },
}

PARTITION_META_PATH = os.path.join("outputs", "partition_meta.json")
with open(PARTITION_META_PATH, "w") as f:
    json.dump(partition_meta, f, indent=2)
print(f"\n     Partition metadata saved → {PARTITION_META_PATH}")

print()

print("  TICKET 3 COMPLETE — 4 Non-IID client DataFrames created with account-level locality.")
