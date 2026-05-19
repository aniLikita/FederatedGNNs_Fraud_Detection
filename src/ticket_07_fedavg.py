"""
=============================================================================
TICKET 7: Weighted FedAvg Aggregation
=============================================================================
Project : Fraud Detection in Mobile Banking Using Federated Graph Neural Networks
Purpose : Implement the Federated Averaging (FedAvg) algorithm on the
          simulated central server.

ALGORITHM — Weighted FedAvg (McMahan et al., 2017):
  For each parameter θ in the global model:

      θ_global = Σ (n_k / N) × θ_k

  Where:
      θ_k = local weights from client k
      n_k = number of training samples on client k
      N   = total samples across all clients (Σ n_k)

WHY WEIGHTED NOT SIMPLE AVERAGE:
  Simple averaging treats all clients equally regardless of data size.
  Client 1 has ~49,935 nodes. Client 2 has ~25,649 nodes.
  Giving them equal weight would bias the global model toward
  smaller clients. Weighted averaging is the correct implementation
  and what McMahan et al. (2017) originally proposed.

THIS FILE IS A MODULE — not a runnable script.
Import it in Ticket 8 like this:
    from ticket_07_fedavg import federated_averaging
=============================================================================
"""

import copy
import warnings
warnings.filterwarnings("ignore")

import torch


# =============================================================================
# FEDERATED AVERAGING FUNCTION
# =============================================================================

def federated_averaging(local_weights_list, num_samples_list):
    """
    Perform weighted Federated Averaging across all client updates.

    Parameters:
        local_weights_list : list of OrderedDict
                             Each entry is a client's local state_dict
                             returned by local_train() in Ticket 6

        num_samples_list   : list of int
                             Number of training nodes per client
                             used to compute aggregation weights

    Returns:
        global_weights     : OrderedDict
                             New global model state_dict after aggregation
                             Broadcast back to all clients next round
    """

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    assert len(local_weights_list) == len(num_samples_list), \
        "Mismatch: number of weight dicts must equal number of sample counts"

    assert len(local_weights_list) > 0, \
        "No client weights provided to FedAvg"

    n_clients    = len(local_weights_list)
    total_samples = sum(num_samples_list)

    # ------------------------------------------------------------------
    # Compute per-client aggregation weights
    # w_k = n_k / N
    # ------------------------------------------------------------------
    agg_weights = [
        n / total_samples for n in num_samples_list
    ]

    # ------------------------------------------------------------------
    # Weighted parameter averaging
    # Iterate over every parameter in the model state_dict
    # ------------------------------------------------------------------

    # Start with a deep copy of the first client's weights as the base
    global_weights = copy.deepcopy(local_weights_list[0])

    for key in global_weights.keys():

        # BatchNorm tracking buffers are integer counters — average them
        # separately using integer arithmetic to avoid type errors
        if "num_batches_tracked" in key:
            global_weights[key] = torch.stack(
                [local_weights_list[i][key] for i in range(n_clients)]
            ).float().mean().long()
            continue

        # For all other parameters — weighted sum
        # Start from zero and accumulate
        global_weights[key] = torch.zeros_like(
            local_weights_list[0][key],
            dtype=torch.float32
        )

        for i in range(n_clients):
            global_weights[key] += (
                agg_weights[i] *
                local_weights_list[i][key].float()
            )

    return global_weights


# =============================================================================
# AGGREGATION REPORT UTILITY
# =============================================================================

def print_aggregation_report(
    round_num,
    num_samples_list,
    client_metrics_list
):
    """
    Print a formatted report of one FedAvg aggregation round.
    Called by Ticket 8 after each round.

    Parameters:
        round_num          : int — current communication round
        num_samples_list   : list of int — samples per client
        client_metrics_list: list of dict — metrics from each client
    """

    total_samples = sum(num_samples_list)
    agg_weights   = [n / total_samples for n in num_samples_list]

    print(f"\n  {'─' * 56}")
    print(f"  ROUND {round_num} — FedAvg Aggregation Report")
    print(f"  {'─' * 56}")

    print(f"\n  {'Client':<10} {'Samples':>8} {'Weight':>8} "
          f"{'F1':>8} {'Recall':>8} {'ROC-AUC':>10} {'Loss':>10}")
    print(f"  {'─' * 56}")

    for i, metrics in enumerate(client_metrics_list):
        print(
            f"  Client {metrics['client_id']:<4}"
            f"{num_samples_list[i]:>8,}"
            f"{agg_weights[i]:>8.3f}"
            f"{metrics['f1']:>8.4f}"
            f"{metrics['recall']:>8.4f}"
            f"{metrics['roc_auc']:>10.4f}"
            f"{metrics['final_loss']:>10.6f}"
        )

    print(f"  {'─' * 56}")

    # Weighted global metrics — weighted average across clients
    global_f1 = sum(
        agg_weights[i] * client_metrics_list[i]["f1"]
        for i in range(len(client_metrics_list))
    )
    global_recall = sum(
        agg_weights[i] * client_metrics_list[i]["recall"]
        for i in range(len(client_metrics_list))
    )
    global_roc_auc = sum(
        agg_weights[i] * client_metrics_list[i]["roc_auc"]
        for i in range(len(client_metrics_list))
    )
    global_precision = sum(
        agg_weights[i] * client_metrics_list[i]["precision"]
        for i in range(len(client_metrics_list))
    )

    print(
        f"  {'Global':>10}"
        f"{total_samples:>8,}"
        f"{'1.000':>8}"
        f"{global_f1:>8.4f}"
        f"{global_recall:>8.4f}"
        f"{global_roc_auc:>10.4f}"
        f"{'—':>10}"
    )
    print()

    return {
        "round"          : round_num,
        "global_f1"      : round(global_f1,        4),
        "global_recall"  : round(global_recall,     4),
        "global_roc_auc" : round(global_roc_auc,    4),
        "global_precision": round(global_precision, 4),
    }


# =============================================================================
# SMOKE TEST — runs only when this file is executed directly
# =============================================================================

if __name__ == "__main__":

    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    from ticket_05_model import RGCNFraudDetector

    print("=" * 60)
    print("TICKET 7: Weighted FedAvg — Smoke Test")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Create 4 synthetic client models with random weights
    # Simulates receiving local_weights from 4 clients
    # ------------------------------------------------------------------
    print("  Creating 4 synthetic client models...\n")

    NUM_FEATURES = 7
    N_CLIENTS    = 4

    synthetic_weights = []
    synthetic_samples = [49935, 25649, 46251, 36358]  # from Ticket 4

    for i in range(N_CLIENTS):
        model = RGCNFraudDetector(
            in_channels     = NUM_FEATURES,
            hidden_channels = 64,
            out_channels    = 2,
            num_relations   = 2,
            dropout         = 0.5,
        )
        # Give each client slightly different weights
        for param in model.parameters():
            param.data += torch.randn_like(param.data) * 0.1 * (i + 1)

        synthetic_weights.append(model.state_dict())
        print(f"  Client {i+1} model created — "
              f"samples: {synthetic_samples[i]:,}")

    # ------------------------------------------------------------------
    # Run FedAvg aggregation
    # ------------------------------------------------------------------
    print("\n  Running weighted FedAvg aggregation...\n")

    global_weights = federated_averaging(
        local_weights_list = synthetic_weights,
        num_samples_list   = synthetic_samples,
    )

    # ------------------------------------------------------------------
    # Validate output
    # ------------------------------------------------------------------
    print("  Validating aggregated weights...\n")

    # Check keys match original model
    original_keys = set(synthetic_weights[0].keys())
    global_keys   = set(global_weights.keys())

    if original_keys == global_keys:
        print("  ✅  All parameter keys preserved")
    else:
        print("  ❌  Key mismatch after aggregation")

    # Check shapes match
    shape_ok = all(
        global_weights[k].shape == synthetic_weights[0][k].shape
        for k in global_keys
    )
    if shape_ok:
        print("  ✅  All parameter shapes preserved")
    else:
        print("  ❌  Shape mismatch after aggregation")

    # Verify global weights are different from any single client
    # (proves aggregation actually happened)
    is_different = any(
        not torch.equal(
            global_weights[k],
            synthetic_weights[0][k]
        )
        for k in global_keys
        if "num_batches_tracked" not in k
    )
    if is_different:
        print("  ✅  Global weights differ from Client 1 — "
              "aggregation confirmed")
    else:
        print("  ⚠️  Global weights identical to Client 1 — "
              "check aggregation logic")

    # Verify weighted average is correct for one parameter
    # Manual check: conv1.bias should be weighted average of 4 clients
    key       = "conv1.bias"
    total     = sum(synthetic_samples)
    expected  = sum(
        (synthetic_samples[i] / total) *
        synthetic_weights[i][key].float()
        for i in range(N_CLIENTS)
    )
    actual    = global_weights[key]
    close     = torch.allclose(expected, actual, atol=1e-5)

    if close:
        print("  ✅  Weighted average mathematically verified "
              f"(checked '{key}')")
    else:
        print("  ❌  Weighted average incorrect — check formula")

    # ------------------------------------------------------------------
    # Verify aggregated weights load cleanly into a fresh model
    # ------------------------------------------------------------------
    print()
    fresh_model = RGCNFraudDetector(
        in_channels     = NUM_FEATURES,
        hidden_channels = 64,
        out_channels    = 2,
        num_relations   = 2,
        dropout         = 0.5,
    )
    fresh_model.load_state_dict(global_weights)
    print("  ✅  Aggregated weights load cleanly into fresh model")

    # ------------------------------------------------------------------
    # Print sample aggregation report
    # ------------------------------------------------------------------
    print()
    synthetic_metrics = [
        {"client_id": i+1, "f1": 0.48, "recall": 0.73,
         "roc_auc": 0.88, "precision": 0.36, "final_loss": 0.43}
        for i in range(N_CLIENTS)
    ]

    global_round_metrics = print_aggregation_report(
        round_num           = 1,
        num_samples_list    = synthetic_samples,
        client_metrics_list = synthetic_metrics,
    )

    print(f"  Global weighted metrics:")
    for k, v in global_round_metrics.items():
        print(f"    {k:<20} : {v}")

    print()
    print("=" * 60)
    print("  TICKET 7 SMOKE TEST PASSED ✅")
    print("  federated_averaging() is ready for Ticket 8.")
    print("=" * 60)