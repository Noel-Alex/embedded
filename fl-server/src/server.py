"""
Flower Federated Learning Aggregation Server

Runs on the laptop / central server. Aggregates model weights
from one or more Raspberry Pi edge nodes using Federated Averaging (FedAvg).
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
import torch
import numpy as np
import flwr as fl
from flwr.common import Metrics, ndarrays_to_parameters
from flwr.server.strategy import FedAvg

# ─── Add parent for model import ────────────────────────────────────────────
# The server needs to know the model architecture to initialize global weights
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "fl-edge-client"))
from src.model import MultimodalHazardNet, extract_weights


# ─── Logging ─────────────────────────────────────────────────────────────────

logger = logging.getLogger("fl-server")


def setup_logging(config: dict) -> None:
    """Configure logging based on config."""
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper())
    log_file = log_cfg.get("file", None)

    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=handlers,
    )


# ─── Metrics Aggregation ────────────────────────────────────────────────────

def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Aggregate metrics from multiple clients using weighted average.
    Weights are proportional to each client's number of samples.
    """
    total_samples = sum(num_samples for num_samples, _ in metrics)
    if total_samples == 0:
        return {}

    # Weighted average of accuracy
    accuracies = [
        num_samples * m.get("accuracy", 0.0) for num_samples, m in metrics
    ]
    avg_accuracy = sum(accuracies) / total_samples

    return {
        "accuracy": avg_accuracy,
        "total_samples": total_samples,
        "num_clients": len(metrics),
    }


# ─── Checkpoint Callback ────────────────────────────────────────────────────

class CheckpointStrategy(FedAvg):
    """
    FedAvg strategy with automatic model checkpointing.
    Saves the global model after each round (or every N rounds).
    """

    def __init__(
        self,
        save_dir: str = "checkpoints",
        save_every_n: int = 5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.save_dir = save_dir
        self.save_every_n = save_every_n
        os.makedirs(save_dir, exist_ok=True)

    def aggregate_fit(self, server_round, results, failures):
        """Aggregate weights and save checkpoint."""
        aggregated = super().aggregate_fit(server_round, results, failures)

        if aggregated is not None:
            parameters, metrics = aggregated

            logger.info(
                f"Round {server_round}: aggregated {len(results)} clients "
                f"({len(failures)} failures)"
            )

            if metrics:
                logger.info(f"  Metrics: {metrics}")

            # Save checkpoint
            if server_round % self.save_every_n == 0:
                self._save_checkpoint(parameters, server_round)

        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate evaluation metrics."""
        if not results:
            return None, {}

        aggregated = super().aggregate_evaluate(server_round, results, failures)

        if aggregated:
            loss, metrics = aggregated
            logger.info(
                f"Round {server_round} eval: loss={loss:.4f}, metrics={metrics}"
            )

        return aggregated

    def _save_checkpoint(self, parameters, round_num: int) -> None:
        """Save aggregated weights as a PyTorch state dict."""
        try:
            # Reconstruct model and load aggregated weights
            model = MultimodalHazardNet()
            weights = fl.common.parameters_to_ndarrays(parameters)

            state_dict = model.state_dict()
            new_state_dict = {}
            for (key, _), weight in zip(state_dict.items(), weights):
                new_state_dict[key] = torch.tensor(weight)

            path = os.path.join(self.save_dir, f"global_model_round_{round_num}.pt")
            torch.save(new_state_dict, path)

            # Also save as "latest"
            latest_path = os.path.join(self.save_dir, "global_model_latest.pt")
            torch.save(new_state_dict, latest_path)

            logger.info(f"  Checkpoint saved: {path}")
        except Exception as e:
            logger.error(f"  Failed to save checkpoint: {e}")


# ─── Server Creation ────────────────────────────────────────────────────────

def create_server(config: dict):
    """Create and configure the Flower server."""
    server_cfg = config.get("server", {})
    ckpt_cfg = config.get("checkpoint", {})

    # Initialize global model weights
    model = MultimodalHazardNet()
    initial_weights = extract_weights(model)
    initial_parameters = ndarrays_to_parameters(initial_weights)

    logger.info(f"Model initialized with {sum(p.numel() for p in model.parameters())} parameters")

    # Create strategy
    strategy = CheckpointStrategy(
        save_dir=ckpt_cfg.get("save_dir", "checkpoints"),
        save_every_n=ckpt_cfg.get("save_every_n_rounds", 5),
        fraction_fit=server_cfg.get("fraction_fit", 1.0),
        fraction_evaluate=server_cfg.get("fraction_evaluate", 1.0),
        min_fit_clients=server_cfg.get("min_fit_clients", 1),
        min_evaluate_clients=server_cfg.get("min_evaluate_clients", 1),
        min_available_clients=server_cfg.get("min_available_clients", 1),
        evaluate_metrics_aggregation_fn=weighted_average,
        initial_parameters=initial_parameters,
    )

    return strategy, server_cfg


def main():
    """Entry point for the FL aggregation server."""

    print("╔════════════════════════════════════════════════════╗")
    print("║  FL Aggregation Server v0.1.0 — Federated Safety  ║")
    print("╚════════════════════════════════════════════════════╝")

    # Load config
    config_path = os.environ.get("FL_SERVER_CONFIG", "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    setup_logging(config)

    strategy, server_cfg = create_server(config)

    address = server_cfg.get("address", "0.0.0.0:8080")
    num_rounds = server_cfg.get("num_rounds", 100)

    logger.info(f"Starting FL server on {address}")
    logger.info(f"Running for {num_rounds} rounds")
    logger.info(f"Min clients: fit={server_cfg.get('min_fit_clients', 1)}, "
                f"eval={server_cfg.get('min_evaluate_clients', 1)}, "
                f"available={server_cfg.get('min_available_clients', 1)}")

    # Start the server
    fl.server.start_server(
        server_address=address,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )

    logger.info("FL server stopped.")


if __name__ == "__main__":
    main()
