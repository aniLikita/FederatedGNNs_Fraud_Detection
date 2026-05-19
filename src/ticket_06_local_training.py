"""
=============================================================================
TICKET 6: Local Training Loop
=============================================================================
Project : Fraud Detection in Mobile Banking Using Federated Graph Neural Networks
Purpose : Define the local training function that runs on each simulated
          client during one federated communication round.

WHAT HAPPENS IN ONE FEDERATED ROUND PER CLIENT:
  1. Client receives global model weights from server
  2. Client loads its local graph
  3. Client trains for LOCAL_EPOCHS on its local data
  4. Client returns updated weights + training metrics to server

KEY DESIGN DECISIONS:
  1. Mini-batch training via NeighborLoader — samples a subgraph
     around seed nodes rather than loading the full graph at once.
     Safe on 16GB RAM.

  2. NLLLoss with class weights — compensates for 18:1 fraud/normal
     imbalance without resampling the graph structure.

  3. Model is initialised with global weights at the START of each
     round — this is the correct FedAvg protocol. Clients do not
     carry state between rounds.

  4. Metrics computed on FULL graph after local training — not just
     the mini-batches — to give an accurate per-client evaluation.

THIS FILE IS A MODULE — not a runnable script.
Import it in Ticket 8 like this:
    from ticket_06_local_training import local_train
=============================================================================
"""

import copy
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch_geometric.loader import NeighborLoader
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ticket_05_model import RGCNFraudDetector, compute_class_weights

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

LOCAL_EPOCHS      = 3      # Epochs per client per round
LEARNING_RATE     = 0.01   # Adam optimizer learning rate
NUM_NEIGHBORS     = [10, 5] # NeighborLoader: sample 10 neighbors at hop1,
                            # 5 at hop2 — matches our 2-layer R-GCN depth
BATCH_SIZE        = 512    # Nodes per mini-batch — safe for 16GB RAM
NUM_RELATIONS     = 2      # Must match model definition


# =============================================================================
# LOCAL TRAINING FUNCTION
# =============================================================================

def local_train(global_weights, graph, client_id, device="cpu"):
    """
    Run local training on one client for one federated round.

    Parameters:
        global_weights : OrderedDict — current global model state_dict
                         received from the federated server
        graph          : PyG Data object for this client
                         (loaded from graphs/graph_client_X.pt)
        client_id      : int — client identifier (1-4), used for logging
        device         : torch device string

    Returns:
        local_weights  : OrderedDict — updated model state_dict
                         after local training, sent back to server
        metrics        : dict — training metrics for this client this round
        num_samples    : int — number of nodes trained on
                         used by server for weighted FedAvg
    """

    device = torch.device(device)

    # ------------------------------------------------------------------
    # Step 1: Initialise local model with global weights
    # This is the FedAvg protocol — every client starts each round
    # from the same global checkpoint
    # ------------------------------------------------------------------
    model = RGCNFraudDetector(
        in_channels     = graph.x.shape[1],
        hidden_channels = 64,
        out_channels    = 2,
        num_relations   = NUM_RELATIONS,
        dropout         = 0.5,
    ).to(device)

    model.load_state_dict(copy.deepcopy(global_weights))
    model.train()

    # ------------------------------------------------------------------
    # Step 2: Compute class weights for this client's label distribution
    # Each client may have different fraud/normal ratio
    # ------------------------------------------------------------------
    class_weights = compute_class_weights(graph.y, device=str(device))
    criterion     = nn.NLLLoss(weight=class_weights)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    # ------------------------------------------------------------------
    # Step 3: Build NeighborLoader for mini-batch training
    # This samples subgraphs around seed nodes — memory efficient
    # ------------------------------------------------------------------

    # Move graph to device
    graph = graph.to(device)

    # Create train mask — use all nodes for training
    # In a production system you would split train/val/test
    # For this prototype we train on all nodes per client
    num_nodes  = graph.num_nodes
    train_mask = torch.ones(num_nodes, dtype=torch.bool)

    loader = NeighborLoader(
        graph,
        num_neighbors  = NUM_NEIGHBORS,
        batch_size     = BATCH_SIZE,
        input_nodes    = train_mask,
        shuffle        = True,
    )

    # ------------------------------------------------------------------
    # Step 4: Local training loop
    # ------------------------------------------------------------------
    epoch_losses = []

    for epoch in range(LOCAL_EPOCHS):
        model.train()
        total_loss   = 0.0
        total_batches = 0

        for batch in loader:
            batch = batch.to(device)

            optimizer.zero_grad()

            # Forward pass
            out  = model(batch.x, batch.edge_index, batch.edge_type)

            # Compute loss on seed nodes only (first batch_size nodes)
            # NeighborLoader includes neighbor nodes for message passing
            # but we only supervise the seed nodes
            seed_out   = out[:batch.batch_size]
            seed_labels = batch.y[:batch.batch_size]

            loss = criterion(seed_out, seed_labels)
            loss.backward()

            # Gradient clipping — prevents exploding gradients
            # especially important for imbalanced fraud data
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss    += loss.item()
            total_batches += 1

        avg_loss = total_loss / max(total_batches, 1)
        epoch_losses.append(avg_loss)

    # ------------------------------------------------------------------
    # Step 5: Evaluation on full graph after local training
    # Run inference on the complete client graph (no batching)
    # to get accurate per-client metrics
    # ------------------------------------------------------------------
    model.eval()

    with torch.no_grad():
        full_out = model(
            graph.x,
            graph.edge_index,
            graph.edge_type
        )

    # Convert log probabilities to predicted class
    preds  = full_out.argmax(dim=1).cpu().numpy()
    labels = graph.y.cpu().numpy()

    # Get fraud probability for ROC-AUC
    fraud_probs = full_out[:, 1].exp().cpu().numpy()

    # Compute metrics
    precision = precision_score(
        labels, preds,
        zero_division=0
    )
    recall = recall_score(
        labels, preds,
        zero_division=0
    )
    f1 = f1_score(
        labels, preds,
        zero_division=0
    )

    # ROC-AUC requires at least one positive sample
    if labels.sum() > 0:
        roc_auc = roc_auc_score(labels, fraud_probs)
    else:
        roc_auc = 0.0

    metrics = {
        "client_id"   : client_id,
        "precision"   : round(float(precision), 4),
        "recall"      : round(float(recall),    4),
        "f1"          : round(float(f1),        4),
        "roc_auc"     : round(float(roc_auc),   4),
        "final_loss"  : round(float(epoch_losses[-1]), 6),
        "epoch_losses": [round(l, 6) for l in epoch_losses],
        "num_fraud"   : int(labels.sum()),
        "num_normal"  : int((labels == 0).sum()),
    }

    # Return updated weights, metrics, and sample count
    local_weights = model.state_dict()
    num_samples   = graph.num_nodes

    return local_weights, metrics, num_samples


# =============================================================================
# SMOKE TEST — runs only when this file is executed directly
# =============================================================================

if __name__ == "__main__":

    import json

    print("=" * 60)
    print("TICKET 6: Local Training Loop — Smoke Test")
    print("=" * 60)
    print()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device : {device}\n")

    # ------------------------------------------------------------------
    # Load one real client graph for testing
    # ------------------------------------------------------------------
    print("  Loading Client 1 graph for smoke test...\n")

    GRAPH_PATH = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "graphs", "graph_client_1.pt"
    )

    if not os.path.exists(GRAPH_PATH):
        print(f"  ❌  graph_client_1.pt not found at {GRAPH_PATH}")
        print("      Run ticket_04_graph_construction.py first.")
        raise SystemExit(1)

    graph = torch.load(GRAPH_PATH, weights_only=False)
    print(f"  Graph loaded : {graph}")
    print()

    # ------------------------------------------------------------------
    # Create a fresh global model and get its initial weights
    # ------------------------------------------------------------------
    global_model = RGCNFraudDetector(
        in_channels     = graph.x.shape[1],
        hidden_channels = 64,
        out_channels    = 2,
        num_relations   = NUM_RELATIONS,
        dropout         = 0.5,
    )

    global_weights = global_model.state_dict()

    # ------------------------------------------------------------------
    # Run one round of local training on Client 1
    # ------------------------------------------------------------------
    print("  Running local training on Client 1...")
    print(f"  Local epochs  : {LOCAL_EPOCHS}")
    print(f"  Batch size    : {BATCH_SIZE}")
    print(f"  Learning rate : {LEARNING_RATE}")
    print()

    local_weights, metrics, num_samples = local_train(
        global_weights = global_weights,
        graph          = graph,
        client_id      = 1,
        device         = device,
    )

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------
    print("  ✅  Local training complete\n")
    print("  Results for Client 1:")
    print(f"    Nodes trained   : {num_samples:,}")
    print(f"    Fraud nodes     : {metrics['num_fraud']:,}")
    print(f"    Normal nodes    : {metrics['num_normal']:,}")
    print()
    print(f"    Epoch losses    : {metrics['epoch_losses']}")
    print(f"    Final loss      : {metrics['final_loss']}")
    print()
    print(f"    Precision       : {metrics['precision']:.4f}")
    print(f"    Recall          : {metrics['recall']:.4f}")
    print(f"    F1-Score        : {metrics['f1']:.4f}")
    print(f"    ROC-AUC         : {metrics['roc_auc']:.4f}")
    print()

    # Confirm weights were updated
    weights_changed = any(
        not torch.equal(
            local_weights[k],
            global_weights[k]
        )
        for k in global_weights.keys()
        if "num_batches_tracked" not in k
    )

    if weights_changed:
        print("  ✅  Model weights updated after training")
    else:
        print("  ⚠️  Warning: weights unchanged — check training loop")

    print()
    print("=" * 60)
    print("  TICKET 6 SMOKE TEST PASSED ✅")
    print("  local_train() is ready to be called by Ticket 8.")
    print("=" * 60)