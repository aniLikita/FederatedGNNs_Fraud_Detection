"""
TICKET 4: Graph Construction (PyG Data Objects)
Purpose : Convert each client DataFrame into a PyTorch Geometric Data object
          with two edge types:
            - Type 0 (shared_origin)      : nodes sharing same nameOrig
            - Type 1 (shared_destination) : nodes sharing same nameDest

KEY DESIGN DECISIONS:
  1. We use standard PyG Data with edge_type tensor — NOT HeteroData.
     RGCNConv expects a flat edge_index + edge_type tensor, not HeteroData.
     This is the correct implementation for R-GCN.

  2. DEGREE CAPPING: Any account appearing in more than MAX_DEGREE
     transactions would create an explosive number of edges (n² problem).
     We cap connections per node to protect RAM on 16GB machines.

  3. nameOrig and nameDest are dropped from node features AFTER edges
     are built — they served their purpose as edge construction keys.

  4. Edge construction is O(group_size²) per account group.
     Degree capping converts this to O(MAX_DEGREE²) worst case.

MEMORY ESTIMATE (with degree capping):
  ~158k nodes × 7 features = small
  Edges per client         = bounded by MAX_DEGREE cap
  Expected RAM per graph   = 50-200MB — safe on 16GB
=============================================================================
"""

import os
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

print("=" * 60)
print("TICKET 4: Graph Construction (PyG Data Objects)")
print("=" * 60)

# =============================================================================
# SECTION 1: Configuration
# =============================================================================

# MAX_DEGREE: Maximum transactions per account allowed to form edges
# Any account with more transactions than this gets randomly sampled down
# This prevents 1 account with 500 transactions creating 125,000 edges
MAX_DEGREE   = 10
RANDOM_STATE = 42

print(f"\n  Max degree cap    : {MAX_DEGREE} connections per account")
print(f"  Random state      : {RANDOM_STATE}")
print()

# =============================================================================
# SECTION 2: Load Metadata
# =============================================================================

print("[STEP 1] Loading metadata...\n")

SLICE_META_PATH     = os.path.join("outputs", "slice_meta.json")
PARTITION_META_PATH = os.path.join("outputs", "partition_meta.json")

with open(SLICE_META_PATH, "r") as f:
    slice_meta = json.load(f)

with open(PARTITION_META_PATH, "r") as f:
    partition_meta = json.load(f)

FEATURE_COLS = slice_meta["feature_cols"]
TYPE_COLS    = slice_meta["encoded_type_cols"]

print(f"  Feature columns ({len(FEATURE_COLS)}) : {FEATURE_COLS}")
print()

# =============================================================================
# SECTION 3: Edge Construction Function
# =============================================================================

def build_edges_for_column(df, col, edge_type_id, max_degree=MAX_DEGREE):
    """
    Build edges between transactions (nodes) that share the same value
    in `col` (either nameOrig or nameDest).

    Parameters:
        df           : client DataFrame with integer node indices
        col          : column to group by (nameOrig or nameDest)
        edge_type_id : 0 for shared_origin, 1 for shared_destination
        max_degree   : max transactions per account before sampling

    Returns:
        edge_index : torch.LongTensor of shape [2, num_edges]
        edge_type  : torch.LongTensor of shape [num_edges]
    """
    src_list  = []
    dst_list  = []

    groups = df.groupby(col).indices  # {account_id: array of row indices}

    for account, indices in groups.items():
        if len(indices) < 2:
            # Single transaction — no edges possible
            continue

        # Degree capping — sample down if too many transactions
        if len(indices) > max_degree:
            np.random.seed(RANDOM_STATE)
            indices = np.random.choice(indices, size=max_degree, replace=False)

        # Create all directed pairs within the group
        indices = list(indices)
        for i in range(len(indices)):
            for j in range(len(indices)):
                if i != j:
                    src_list.append(indices[i])
                    dst_list.append(indices[j])

    if len(src_list) == 0:
        # No edges found for this type — return empty tensors
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type  = torch.zeros(0, dtype=torch.long)
    else:
        edge_index = torch.tensor(
            [src_list, dst_list],
            dtype=torch.long
        )
        edge_type = torch.full(
            (len(src_list),),
            fill_value=edge_type_id,
            dtype=torch.long
        )

    return edge_index, edge_type


# =============================================================================
# SECTION 4: Graph Construction Per Client
# =============================================================================

print("[STEP 2] Building graphs for each client...\n")
print("  ⚠️  This may take 5-15 minutes on CPU. Please wait.\n")

os.makedirs("graphs", exist_ok=True)

graph_summary = {}

for client_id in [1, 2, 3, 4]:

    print(f"  --- Client {client_id} ---")

    # Load client DataFrame
    client_path = os.path.join("outputs", f"client_{client_id}.pkl")
    with open(client_path, "rb") as f:
        client_df = pickle.load(f)

    print(f"    Rows loaded      : {len(client_df):,}")

    # Reset index to ensure clean 0-based node indices
    client_df = client_df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step A: Extract node features (numerical + one-hot type columns)
    # nameOrig and nameDest are NOT included in features
    # ------------------------------------------------------------------
    x = torch.tensor(
        client_df[FEATURE_COLS].values,
        dtype=torch.float
    )
    print(f"    Node feature shape : {x.shape}")

    # ------------------------------------------------------------------
    # Step B: Extract labels
    # ------------------------------------------------------------------
    y = torch.tensor(
        client_df["isFraud"].values,
        dtype=torch.long
    )
    print(f"    Label shape        : {y.shape}")
    print(f"    Fraud nodes        : {y.sum().item():,}")

    # ------------------------------------------------------------------
    # Step C: Build Type 0 edges — shared_origin (same nameOrig)
    # ------------------------------------------------------------------
    print(f"    Building shared_origin edges (Type 0)...")
    edge_index_0, edge_type_0 = build_edges_for_column(
        client_df, "nameOrig", edge_type_id=0
    )
    print(f"    Type 0 edges       : {edge_index_0.shape[1]:,}")

    # ------------------------------------------------------------------
    # Step D: Build Type 1 edges — shared_destination (same nameDest)
    # ------------------------------------------------------------------
    print(f"    Building shared_destination edges (Type 1)...")
    edge_index_1, edge_type_1 = build_edges_for_column(
        client_df, "nameDest", edge_type_id=1
    )
    print(f"    Type 1 edges       : {edge_index_1.shape[1]:,}")

    # ------------------------------------------------------------------
    # Step E: Concatenate both edge types
    # ------------------------------------------------------------------
    edge_index = torch.cat([edge_index_0, edge_index_1], dim=1)
    edge_type  = torch.cat([edge_type_0,  edge_type_1],  dim=0)

    print(f"    Total edges        : {edge_index.shape[1]:,}")

    # ------------------------------------------------------------------
    # Step F: Validate edge index bounds
    # ------------------------------------------------------------------
    if edge_index.shape[1] > 0:
        max_node_idx = edge_index.max().item()
        if max_node_idx >= len(client_df):
            print(f"    ❌  Edge index out of bounds: {max_node_idx} >= {len(client_df)}")
            raise ValueError("Edge index references non-existent node.")
        else:
            print(f"    ✅  Edge index bounds valid")

    # ------------------------------------------------------------------
    # Step G: Build PyG Data object
    # ------------------------------------------------------------------
    graph = Data(
        x          = x,
        edge_index = edge_index,
        edge_type  = edge_type,
        y          = y,
        num_nodes  = len(client_df),
    )

    # Store client size for weighted FedAvg in Ticket 7
    graph.num_train_nodes = len(client_df)

    print(f"    PyG Data object    : {graph}")

    # ------------------------------------------------------------------
    # Step H: Save graph
    # ------------------------------------------------------------------
    graph_path = os.path.join("graphs", f"graph_client_{client_id}.pt")
    torch.save(graph, graph_path)
    print(f"    ✅  Saved → {graph_path}")

    # Store summary
    graph_summary[client_id] = {
        "num_nodes"    : int(graph.num_nodes),
        "num_edges"    : int(edge_index.shape[1]),
        "num_features" : int(x.shape[1]),
        "num_fraud"    : int(y.sum().item()),
        "edge_type_0"  : int(edge_index_0.shape[1]),
        "edge_type_1"  : int(edge_index_1.shape[1]),
    }

    print()

# =============================================================================
# SECTION 5: Graph Summary Report
# =============================================================================

print("[STEP 3] Graph construction summary...\n")

print(f"  {'Client':<10} {'Nodes':>8} {'Edges':>10} "
      f"{'Type0':>10} {'Type1':>10} {'Fraud':>8} {'Features':>10}")
print("  " + "-" * 70)

for client_id in [1, 2, 3, 4]:
    s = graph_summary[client_id]
    print(f"  Client {client_id:<4} "
          f"{s['num_nodes']:>8,} "
          f"{s['num_edges']:>10,} "
          f"{s['edge_type_0']:>10,} "
          f"{s['edge_type_1']:>10,} "
          f"{s['num_fraud']:>8,} "
          f"{s['num_features']:>10,}")

print()

# =============================================================================
# SECTION 6: Save Graph Metadata
# =============================================================================

GRAPH_META_PATH = os.path.join("outputs", "graph_meta.json")
with open(GRAPH_META_PATH, "w") as f:
    json.dump(graph_summary, f, indent=2)

print(f"  ✅  Graph metadata saved → {GRAPH_META_PATH}")

print()
print("=" * 60)
print("  TICKET 4 COMPLETE ✅")
print("  Next → Ticket 5: R-GCN Model Definition")
print("=" * 60)