"""
=============================================================================
TICKET 5: R-GCN Model Definition
=============================================================================
Project : Fraud Detection in Mobile Banking Using Federated Graph Neural Networks
Purpose : Define the Relational Graph Convolutional Network (R-GCN) model
          as an importable Python class.

ARCHITECTURE OVERVIEW:
  Input → RGCNConv(7 → 64) → BatchNorm → ReLU → Dropout
        → RGCNConv(64 → 32) → BatchNorm → ReLU → Dropout
        → Linear(32 → 2) → LogSoftmax
        → Output: class probabilities [normal, fraud]

KEY DESIGN DECISIONS:
  1. num_relations=2 — model learns SEPARATE weight matrices for:
       - Type 0 (shared_origin)
       - Type 1 (shared_destination)
     A homogeneous GCN would merge these into one matrix, losing the
     structural difference between edge types that is our key insight.

  2. BatchNorm after each convolution — stabilises training on
     imbalanced fraud/normal node distributions

  3. Dropout(0.5) — regularisation to prevent overfitting on the
     minority fraud class

  4. LogSoftmax output — pairs with NLLLoss for numerically stable
     training on imbalanced classes

  5. Class weights in loss function — compensates for 18:1 imbalance
     without resampling the graph structure

THIS FILE IS A MODULE — not a runnable script.
Import it in Tickets 6 and 8 like this:
    from ticket_05_model import RGCNFraudDetector
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv

# =============================================================================
# MODEL DEFINITION
# =============================================================================

class RGCNFraudDetector(nn.Module):
    """
    Relational Graph Convolutional Network for fraud detection.

    Parameters:
        in_channels   : number of input node features (7 in our case)
        hidden_channels: size of hidden layer (default 64)
        out_channels  : number of output classes (2: normal, fraud)
        num_relations : number of edge types (2: shared_origin, shared_dest)
        dropout       : dropout probability (default 0.5)
    """

    def __init__(
        self,
        in_channels    : int = 7,
        hidden_channels: int = 64,
        out_channels   : int = 2,
        num_relations  : int = 2,
        dropout        : float = 0.5,
    ):
        super(RGCNFraudDetector, self).__init__()

        self.dropout = dropout

        # ------------------------------------------------------------------
        # Layer 1: R-GCN Convolution (input → hidden)
        # num_relations=2 forces separate W matrices per edge type
        # ------------------------------------------------------------------
        self.conv1 = RGCNConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            num_relations=num_relations,
        )
        self.bn1 = nn.BatchNorm1d(hidden_channels)

        # ------------------------------------------------------------------
        # Layer 2: R-GCN Convolution (hidden → compressed)
        # ------------------------------------------------------------------
        self.conv2 = RGCNConv(
            in_channels=hidden_channels,
            out_channels=32,
            num_relations=num_relations,
        )
        self.bn2 = nn.BatchNorm1d(32)

        # ------------------------------------------------------------------
        # Output Layer: Linear classifier
        # ------------------------------------------------------------------
        self.classifier = nn.Linear(32, out_channels)

    def forward(self, x, edge_index, edge_type):
        """
        Forward pass.

        Parameters:
            x          : node feature matrix [num_nodes, in_channels]
            edge_index : edge connectivity [2, num_edges]
            edge_type  : edge type per edge [num_edges]

        Returns:
            log_probs  : log probabilities [num_nodes, out_channels]
        """

        # ------------------------------------------------------------------
        # Layer 1 forward
        # ------------------------------------------------------------------
        x = self.conv1(x, edge_index, edge_type)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # ------------------------------------------------------------------
        # Layer 2 forward
        # ------------------------------------------------------------------
        x = self.conv2(x, edge_index, edge_type)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # ------------------------------------------------------------------
        # Classification head
        # ------------------------------------------------------------------
        x = self.classifier(x)

        return F.log_softmax(x, dim=1)

    def reset_parameters(self):
        """
        Reset all layer parameters.
        Called on each client at the start of each FL round
        to ensure clean local initialisation from global weights.
        """
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        self.bn1.reset_parameters()
        self.bn2.reset_parameters()
        self.classifier.reset_parameters()


# =============================================================================
# MODEL INSPECTION UTILITY
# =============================================================================

def get_model_summary(model, in_channels=7):
    """
    Print a clean summary of the model architecture and parameter count.
    Call this once before training to confirm the model is built correctly.
    """
    print("=" * 60)
    print("  R-GCN FRAUD DETECTOR — MODEL SUMMARY")
    print("=" * 60)
    print(f"  Architecture:")
    print(f"    Input features     : {in_channels}")
    print(f"    RGCNConv Layer 1   : {in_channels} → 64  (num_relations=2)")
    print(f"    BatchNorm + ReLU + Dropout(0.5)")
    print(f"    RGCNConv Layer 2   : 64 → 32  (num_relations=2)")
    print(f"    BatchNorm + ReLU + Dropout(0.5)")
    print(f"    Linear Classifier  : 32 → 2")
    print(f"    Output             : LogSoftmax → [P(normal), P(fraud)]")
    print()

    total_params   = sum(p.numel() for p in model.parameters())
    trainable      = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"  Parameters:")
    print(f"    Total              : {total_params:,}")
    print(f"    Trainable          : {trainable:,}")
    print()

    print(f"  Layer breakdown:")
    for name, param in model.named_parameters():
        print(f"    {name:<40} {str(list(param.shape)):<20} "
              f"{param.numel():>8,} params")
    print("=" * 60)


def compute_class_weights(y_tensor, device="cpu"):
    """
    Compute class weights to handle 18:1 fraud/normal imbalance.
    Used in the loss function during local training in Ticket 6.

    Formula: weight[c] = total_samples / (num_classes * count[c])
    This gives higher weight to the minority fraud class.

    Parameters:
        y_tensor : label tensor [num_nodes] with values 0 or 1
        device   : torch device string

    Returns:
        class_weights : torch.FloatTensor of shape [2]
    """
    n_total  = len(y_tensor)
    n_normal = (y_tensor == 0).sum().item()
    n_fraud  = (y_tensor == 1).sum().item()

    if n_fraud == 0:
        # Client has no fraud — equal weights
        # This handles Clients 3 and 4 edge case
        weight_normal = 1.0
        weight_fraud  = 1.0
    else:
        weight_normal = n_total / (2.0 * n_normal)
        weight_fraud  = n_total / (2.0 * n_fraud)

    weights = torch.tensor(
        [weight_normal, weight_fraud],
        dtype=torch.float
    ).to(device)

    return weights


# =============================================================================
# QUICK SMOKE TEST — runs only when this file is executed directly
# =============================================================================

if __name__ == "__main__":

    print("\nRunning Ticket 5 smoke test...\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}\n")

    # Instantiate model
    model = RGCNFraudDetector(
        in_channels     = 7,
        hidden_channels = 64,
        out_channels    = 2,
        num_relations   = 2,
        dropout         = 0.5,
    ).to(device)

    # Print architecture summary
    get_model_summary(model, in_channels=7)

    # ------------------------------------------------------------------
    # Synthetic mini-graph test
    # 100 nodes, 7 features, 200 edges, 2 edge types
    # ------------------------------------------------------------------
    print("\n  Running forward pass on synthetic mini-graph...")

    num_nodes  = 100
    num_edges  = 200
    num_fraud  = 10

    # Synthetic node features
    x = torch.randn(num_nodes, 7).to(device)

    # Synthetic edges — random pairs
    edge_index = torch.randint(0, num_nodes, (2, num_edges)).to(device)

    # Synthetic edge types — mix of 0 and 1
    edge_type = torch.randint(0, 2, (num_edges,)).to(device)

    # Synthetic labels — 10% fraud
    y = torch.zeros(num_nodes, dtype=torch.long)
    y[:num_fraud] = 1
    y = y.to(device)

    # Forward pass
    model.train()
    out = model(x, edge_index, edge_type)

    print(f"  Input  shape  : {x.shape}")
    print(f"  Output shape  : {out.shape}")
    print(f"  Output sample : {out[:3].detach().cpu()}")
    print()

    # Test loss computation with class weights
    class_weights = compute_class_weights(y, device=str(device))
    print(f"  Class weights : normal={class_weights[0]:.4f}, "
          f"fraud={class_weights[1]:.4f}")

    criterion = nn.NLLLoss(weight=class_weights)
    loss      = criterion(out, y)
    print(f"  Loss value    : {loss.item():.6f}")

    # Test backward pass
    loss.backward()
    print(f"  Backward pass : ✅ gradients computed")

    # Test reset parameters
    model.reset_parameters()
    print(f"  reset_parameters() : ✅ works correctly")

    print()
    print("=" * 60)
    print("  TICKET 5 SMOKE TEST PASSED ✅")
    print("  This file is ready to be imported by Ticket 6.")
    print("=" * 60)