"""
=============================================================================
TICKET 8: Evaluation & MLflow Logging — Master Orchestrator
=============================================================================
Project : Fraud Detection in Mobile Banking Using Federated Graph Neural Networks
Purpose : Run the complete Federated Learning experiment across all
          communication rounds, log metrics to MLflow, and produce
          the final evaluation report.

EXPERIMENT FLOW:
  1. Initialise global R-GCN model
  2. For each communication round:
     a. Broadcast global weights to all 4 clients
     b. Each client runs local_train() — Ticket 6
     c. Server aggregates via federated_averaging() — Ticket 7
     d. Log metrics to MLflow
  3. Save final global model
  4. Print complete experiment report
  5. Generate metric progression table for your report

HYPERPARAMETERS:
  NUM_ROUNDS  : 10  — number of federated communication rounds
  NUM_CLIENTS : 4   — simulated federated participants
  LOCAL_EPOCHS: 3   — defined in Ticket 6
  BATCH_SIZE  : 512 — defined in Ticket 6
=============================================================================
"""

import os
import sys
import json
import copy
import time
import warnings
warnings.filterwarnings("ignore")

import torch
import mlflow
import mlflow.pytorch
import pandas as pd

# Add src/ to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ticket_05_model       import RGCNFraudDetector, get_model_summary
from ticket_06_local_training import local_train
from ticket_07_fedavg      import federated_averaging, print_aggregation_report

# =============================================================================
# SECTION 1: Experiment Configuration
# =============================================================================

NUM_ROUNDS    = 10
NUM_CLIENTS   = 4
NUM_RELATIONS = 2
NUM_FEATURES  = 7
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
GRAPHS_DIR        = "graphs"
OUTPUTS_DIR       = "outputs"
MODELS_DIR        = "outputs"
GRAPH_META_PATH   = os.path.join(OUTPUTS_DIR, "graph_meta.json")
PARTITION_META_PATH = os.path.join(OUTPUTS_DIR, "partition_meta.json")

print("=" * 60)
print("TICKET 8: FL Experiment — Master Orchestrator")
print("=" * 60)
print(f"\n  Device          : {DEVICE.upper()}")
print(f"  FL Rounds       : {NUM_ROUNDS}")
print(f"  Clients         : {NUM_CLIENTS}")
print(f"  Num Features    : {NUM_FEATURES}")
print(f"  Num Relations   : {NUM_RELATIONS}")
print()

# =============================================================================
# SECTION 2: Load All Client Graphs
# =============================================================================

print("[STEP 1] Loading client graphs...\n")

client_graphs = {}
for client_id in range(1, NUM_CLIENTS + 1):
    path = os.path.join(GRAPHS_DIR, f"graph_client_{client_id}.pt")
    if not os.path.exists(path):
        print(f"  ❌  {path} not found. Run Ticket 4 first.")
        raise SystemExit(1)
    graph = torch.load(path, weights_only=False)
    client_graphs[client_id] = graph
    print(f"  ✅  Client {client_id} : {graph.num_nodes:,} nodes | "
          f"{graph.edge_index.shape[1]:,} edges | "
          f"{graph.y.sum().item():,} fraud")

print()

# =============================================================================
# SECTION 3: Initialise Global Model
# =============================================================================

print("[STEP 2] Initialising global R-GCN model...\n")

global_model = RGCNFraudDetector(
    in_channels     = NUM_FEATURES,
    hidden_channels = 64,
    out_channels    = 2,
    num_relations   = NUM_RELATIONS,
    dropout         = 0.5,
).to(DEVICE)

get_model_summary(global_model, in_channels=NUM_FEATURES)

global_weights = global_model.state_dict()

# =============================================================================
# SECTION 4: MLflow Experiment Setup
# =============================================================================

print("[STEP 3] Setting up MLflow experiment...\n")

EXPERIMENT_NAME = "Federated_RGCN_Fraud_Detection"

mlflow.set_tracking_uri("mlruns")
mlflow.set_experiment(EXPERIMENT_NAME)

print(f"  Experiment : {EXPERIMENT_NAME}")
print(f"  Tracking   : mlruns/")
print()

# =============================================================================
# SECTION 5: Federated Learning Loop
# =============================================================================

print("[STEP 4] Starting Federated Learning loop...\n")
print("=" * 60)

# Storage for results table
all_round_metrics = []
experiment_start  = time.time()

with mlflow.start_run(run_name=f"FL_{NUM_ROUNDS}rounds_{NUM_CLIENTS}clients"):

    # Log experiment hyperparameters
    mlflow.log_params({
        "num_rounds"      : NUM_ROUNDS,
        "num_clients"     : NUM_CLIENTS,
        "num_features"    : NUM_FEATURES,
        "num_relations"   : NUM_RELATIONS,
        "hidden_channels" : 64,
        "dropout"         : 0.5,
        "learning_rate"   : 0.01,
        "local_epochs"    : 3,
        "batch_size"      : 512,
        "device"          : DEVICE,
        "model"           : "RGCNFraudDetector",
        "aggregation"     : "WeightedFedAvg",
    })

    for round_num in range(1, NUM_ROUNDS + 1):

        round_start = time.time()
        print(f"\n  🔄  ROUND {round_num}/{NUM_ROUNDS}")

        # ------------------------------------------------------------------
        # Step A: Local training on all clients
        # ------------------------------------------------------------------
        local_weights_list  = []
        num_samples_list    = []
        client_metrics_list = []

        for client_id in range(1, NUM_CLIENTS + 1):

            print(f"    Training Client {client_id}...", end=" ", flush=True)

            local_weights, metrics, num_samples = local_train(
                global_weights = copy.deepcopy(global_weights),
                graph          = client_graphs[client_id],
                client_id      = client_id,
                device         = DEVICE,
            )

            local_weights_list.append(local_weights)
            num_samples_list.append(num_samples)
            client_metrics_list.append(metrics)

            print(f"F1={metrics['f1']:.4f} | "
                  f"Recall={metrics['recall']:.4f} | "
                  f"ROC-AUC={metrics['roc_auc']:.4f}")

            # Log per-client metrics to MLflow
            mlflow.log_metrics({
                f"client{client_id}_f1"       : metrics["f1"],
                f"client{client_id}_recall"   : metrics["recall"],
                f"client{client_id}_precision": metrics["precision"],
                f"client{client_id}_roc_auc"  : metrics["roc_auc"],
                f"client{client_id}_loss"     : metrics["final_loss"],
            }, step=round_num)

        # ------------------------------------------------------------------
        # Step B: FedAvg Aggregation
        # ------------------------------------------------------------------
        print(f"    Aggregating via weighted FedAvg...", end=" ", flush=True)

        global_weights = federated_averaging(
            local_weights_list = local_weights_list,
            num_samples_list   = num_samples_list,
        )
        print("✅")

        # ------------------------------------------------------------------
        # Step C: Compute and log global metrics
        # ------------------------------------------------------------------
        total_samples = sum(num_samples_list)
        agg_weights   = [n / total_samples for n in num_samples_list]

        global_f1 = sum(
            agg_weights[i] * client_metrics_list[i]["f1"]
            for i in range(NUM_CLIENTS)
        )
        global_recall = sum(
            agg_weights[i] * client_metrics_list[i]["recall"]
            for i in range(NUM_CLIENTS)
        )
        global_precision = sum(
            agg_weights[i] * client_metrics_list[i]["precision"]
            for i in range(NUM_CLIENTS)
        )
        global_roc_auc = sum(
            agg_weights[i] * client_metrics_list[i]["roc_auc"]
            for i in range(NUM_CLIENTS)
        )

        round_time = time.time() - round_start

        # Log global metrics to MLflow
        mlflow.log_metrics({
            "global_f1"        : round(global_f1,        4),
            "global_recall"    : round(global_recall,     4),
            "global_precision" : round(global_precision,  4),
            "global_roc_auc"   : round(global_roc_auc,    4),
            "round_time_secs"  : round(round_time,        2),
        }, step=round_num)

        # Store for final report
        round_record = {
            "round"      : round_num,
            "precision"  : round(global_precision, 4),
            "recall"     : round(global_recall,    4),
            "f1"         : round(global_f1,        4),
            "roc_auc"    : round(global_roc_auc,   4),
            "time_secs"  : round(round_time,       2),
        }

        # Add per-client F1 for detailed table
        for i, m in enumerate(client_metrics_list):
            round_record[f"c{i+1}_f1"]     = m["f1"]
            round_record[f"c{i+1}_recall"] = m["recall"]

        all_round_metrics.append(round_record)

        # Print round summary
        print(f"\n    Round {round_num} Summary:")
        print(f"      Global Precision : {global_precision:.4f}")
        print(f"      Global Recall    : {global_recall:.4f}")
        print(f"      Global F1        : {global_f1:.4f}")
        print(f"      Global ROC-AUC   : {global_roc_auc:.4f}")
        print(f"      Round time       : {round_time:.1f}s")

    # ------------------------------------------------------------------
    # Step D: Save final global model
    # ------------------------------------------------------------------
    os.makedirs(MODELS_DIR, exist_ok=True)
    final_model_path = os.path.join(MODELS_DIR, "final_global_model.pt")

    # Load final weights into model and save
    global_model.load_state_dict(global_weights)
    torch.save(global_model.state_dict(), final_model_path)

    mlflow.log_artifact(final_model_path)
    print(f"\n  ✅  Final global model saved → {final_model_path}")

    # Log total experiment time
    total_time = time.time() - experiment_start
    mlflow.log_metric("total_experiment_time_secs", total_time)

# =============================================================================
# SECTION 6: Final Experiment Report
# =============================================================================

print("\n")
print("=" * 60)
print("  FINAL EXPERIMENT REPORT")
print("=" * 60)

results_df = pd.DataFrame(all_round_metrics)

# ------------------------------------------------------------------
# Table 1: Global metrics per round
# ------------------------------------------------------------------
print("\n  Table 1 — Global Federated Metrics Per Round")
print(f"\n  {'Round':>6} {'Precision':>10} {'Recall':>8} "
      f"{'F1':>8} {'ROC-AUC':>10} {'Time(s)':>9}")
print("  " + "-" * 55)

for _, row in results_df.iterrows():
    print(f"  {int(row['round']):>6} "
          f"{row['precision']:>10.4f} "
          f"{row['recall']:>8.4f} "
          f"{row['f1']:>8.4f} "
          f"{row['roc_auc']:>10.4f} "
          f"{row['time_secs']:>9.1f}")

print()

# ------------------------------------------------------------------
# Table 2: Per-client F1 progression
# ------------------------------------------------------------------
print("  Table 2 — Per-Client F1 Score Per Round")
print(f"\n  {'Round':>6} {'Client1':>9} {'Client2':>9} "
      f"{'Client3':>9} {'Client4':>9}")
print("  " + "-" * 45)

for _, row in results_df.iterrows():
    print(f"  {int(row['round']):>6} "
          f"{row['c1_f1']:>9.4f} "
          f"{row['c2_f1']:>9.4f} "
          f"{row['c3_f1']:>9.4f} "
          f"{row['c4_f1']:>9.4f}")

print()

# ------------------------------------------------------------------
# Table 3: Per-client Recall progression
# ------------------------------------------------------------------
print("  Table 3 — Per-Client Recall Per Round")
print(f"\n  {'Round':>6} {'Client1':>9} {'Client2':>9} "
      f"{'Client3':>9} {'Client4':>9}")
print("  " + "-" * 45)

for _, row in results_df.iterrows():
    print(f"  {int(row['round']):>6} "
          f"{row['c1_recall']:>9.4f} "
          f"{row['c2_recall']:>9.4f} "
          f"{row['c3_recall']:>9.4f} "
          f"{row['c4_recall']:>9.4f}")

print()

# ------------------------------------------------------------------
# Best round summary
# ------------------------------------------------------------------
best_f1_row    = results_df.loc[results_df["f1"].idxmax()]
best_recall_row = results_df.loc[results_df["recall"].idxmax()]
best_auc_row   = results_df.loc[results_df["roc_auc"].idxmax()]

print("  Best Results Across All Rounds:")
print(f"    Best F1       : {best_f1_row['f1']:.4f} "
      f"(Round {int(best_f1_row['round'])})")
print(f"    Best Recall   : {best_recall_row['recall']:.4f} "
      f"(Round {int(best_recall_row['round'])})")
print(f"    Best ROC-AUC  : {best_auc_row['roc_auc']:.4f} "
      f"(Round {int(best_auc_row['round'])})")
print(f"    Total time    : {total_time/60:.1f} minutes")

# ------------------------------------------------------------------
# Improvement analysis — Round 1 vs Final Round
# ------------------------------------------------------------------
round_1 = results_df[results_df["round"] == 1].iloc[0]
round_n = results_df[results_df["round"] == NUM_ROUNDS].iloc[0]

f1_improvement      = round_n["f1"]      - round_1["f1"]
recall_improvement  = round_n["recall"]  - round_1["recall"]
auc_improvement     = round_n["roc_auc"] - round_1["roc_auc"]

print()
print(f"  Improvement — Round 1 → Round {NUM_ROUNDS}:")
print(f"    F1       : {round_1['f1']:.4f} → {round_n['f1']:.4f} "
      f"({'+'if f1_improvement>=0 else ''}{f1_improvement:.4f})")
print(f"    Recall   : {round_1['recall']:.4f} → {round_n['recall']:.4f} "
      f"({'+'if recall_improvement>=0 else ''}{recall_improvement:.4f})")
print(f"    ROC-AUC  : {round_1['roc_auc']:.4f} → {round_n['roc_auc']:.4f} "
      f"({'+'if auc_improvement>=0 else ''}{auc_improvement:.4f})")

# ------------------------------------------------------------------
# Save results to CSV for your report
# ------------------------------------------------------------------
CSV_PATH = os.path.join(OUTPUTS_DIR, "experiment_results.csv")
results_df.to_csv(CSV_PATH, index=False)
print(f"\n  ✅  Results saved to CSV → {CSV_PATH}")

# =============================================================================
# SECTION 7: MLflow UI Instructions
# =============================================================================

print()
print("=" * 60)
print("  EXPERIMENT COMPLETE ✅")
print("=" * 60)
print()
print("  To view interactive charts in MLflow UI:")
print("  1. Open a NEW terminal in your fraud_fgnn/ folder")
print("  2. Activate venv: venv\\Scripts\\activate")
print("  3. Run: mlflow ui")
print("  4. Open browser: http://127.0.0.1:5000")
print()
print("  Your experiment metrics, charts, and model")
print("  are all stored and viewable in the MLflow UI.")
print()
print("  Output files produced:")
print(f"    outputs/final_global_model.pt")
print(f"    outputs/experiment_results.csv")
print(f"    mlruns/ (MLflow tracking data)")
print("=" * 60)