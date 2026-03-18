"""
Flower Federated Learning Client

Implements flwr.client.NumPyClient to participate in
federated averaging rounds with the central server.
"""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from typing import List, Tuple, Dict

import numpy as np
import flwr as fl

from .model import MultimodalHazardNet, extract_weights, load_weights
from .data_buffer import DataBuffer


class HazardFlowerClient(fl.client.NumPyClient):
    """
    Flower NumPyClient for the multimodal hazard detection model.

    - get_parameters: returns current model weights
    - set_parameters: loads weights from the aggregation server
    - fit: trains locally on the data buffer
    - evaluate: computes loss on a validation split
    """

    def __init__(
        self,
        model: MultimodalHazardNet,
        data_buffer: DataBuffer,
        device: torch.device,
        local_epochs: int = 3,
        learning_rate: float = 1e-4,
        batch_size: int = 16,
    ):
        self.model = model
        self.data_buffer = data_buffer
        self.device = device
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """Return the current model weights."""
        return extract_weights(self.model)

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Load model weights from the server."""
        load_weights(self.model, parameters)

    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Train the model locally on the data buffer.

        Args:
            parameters: Global model weights from server
            config: Training configuration from server

        Returns:
            Updated weights, number of samples trained on, metrics dict
        """
        # Load the global model weights
        self.set_parameters(parameters)

        # Get training data from buffer
        data = self.data_buffer.get_all()
        if data is None:
            print("[FL Client] No training data available, skipping fit")
            return self.get_parameters(config), 0, {"status": "no_data"}

        images, sensors, labels = data
        num_samples = len(labels)

        print(f"[FL Client] Training on {num_samples} local samples "
              f"for {self.local_epochs} epochs")

        # Create data loader
        dataset = TensorDataset(images, sensors, labels)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
        )

        # Train
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate
        )
        criterion = nn.BCELoss()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            for img_batch, sensor_batch, label_batch in loader:
                img_batch = img_batch.to(self.device)
                sensor_batch = sensor_batch.to(self.device)
                label_batch = label_batch.to(self.device)

                optimizer.zero_grad()
                output = self.model(img_batch, sensor_batch)
                loss = criterion(output, label_batch)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(label_batch)

                # Accuracy
                predicted = (output > 0.5).float()
                total_correct += (predicted == label_batch).sum().item()
                total_samples += len(label_batch)

            avg_epoch_loss = epoch_loss / num_samples
            print(f"  Epoch {epoch + 1}/{self.local_epochs}: loss={avg_epoch_loss:.4f}")
            total_loss += avg_epoch_loss

        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        avg_loss = total_loss / self.local_epochs

        self.model.eval()

        metrics = {
            "loss": avg_loss,
            "accuracy": accuracy,
            "num_samples": num_samples,
        }
        print(f"[FL Client] Fit complete: loss={avg_loss:.4f}, acc={accuracy:.3f}")

        return self.get_parameters(config), num_samples, metrics

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        """
        Evaluate the model on local data.

        Returns:
            Loss, number of samples, metrics dict
        """
        self.set_parameters(parameters)

        data = self.data_buffer.get_all()
        if data is None:
            return 0.0, 0, {"status": "no_data"}

        images, sensors, labels = data
        num_samples = len(labels)

        self.model.eval()
        criterion = nn.BCELoss()

        with torch.no_grad():
            # Process in batches to avoid OOM
            total_loss = 0.0
            total_correct = 0

            for i in range(0, num_samples, self.batch_size):
                end = min(i + self.batch_size, num_samples)
                img_batch = images[i:end].to(self.device)
                sensor_batch = sensors[i:end].to(self.device)
                label_batch = labels[i:end].to(self.device)

                output = self.model(img_batch, sensor_batch)
                loss = criterion(output, label_batch)
                total_loss += loss.item() * len(label_batch)

                predicted = (output > 0.5).float()
                total_correct += (predicted == label_batch).sum().item()

        avg_loss = total_loss / num_samples
        accuracy = total_correct / num_samples

        return avg_loss, num_samples, {"accuracy": accuracy}


def start_fl_client(
    model: MultimodalHazardNet,
    data_buffer: DataBuffer,
    device: torch.device,
    server_address: str,
    config: dict,
) -> None:
    """
    Start a Flower client and connect to the FL server.
    This function blocks until the FL round is complete.
    """
    fl_config = config.get("federated", {})

    client = HazardFlowerClient(
        model=model,
        data_buffer=data_buffer,
        device=device,
        local_epochs=fl_config.get("local_epochs", 3),
        learning_rate=fl_config.get("learning_rate", 1e-4),
        batch_size=fl_config.get("batch_size", 16),
    )

    print(f"[FL Client] Connecting to server at {server_address}...")

    try:
        fl.client.start_numpy_client(
            server_address=server_address,
            client=client,
        )
        print("[FL Client] Federated round complete")
    except Exception as e:
        print(f"[FL Client] Failed to connect to server: {e}")
