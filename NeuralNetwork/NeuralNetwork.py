import json
import os
from datetime import datetime
from typing import Any
import numpy as np

INPUT_SIZE = 6                  # [arm_x, arm_y, goal_x, goal_y, demo_vx, demo_vy]
OUTPUT_SIZE = 7                 # [M1+, M1-, M2+, M2-, M3+, M3-, HOLD]
HIDDEN_LAYERS = [16, 16]        # Neurons per hidden layer

EPOCHS = 10000                  # Training iterations
LEARNING_RATE = 0.05            # Gradient descent step size
TEST_RATIO = 0.2                # 20% validation split
RANDOM_SEED = 42                # Seed for reproducible initialization

WEIGHTS_FILE = "model_weights.json"
BACKUP_DIR = "backups"


# =====================================================================
# GENERAL PURPOSE NEURAL NETWORK ENGINE (PURE NUMPY)
# =====================================================================
class NeuralNetwork:
    def __init__(
        self,
        input_dim: int = INPUT_SIZE,
        hidden_layers: list[int] | tuple[int, ...] = HIDDEN_LAYERS,
        output_dim: int = OUTPUT_SIZE,
        lr: float = LEARNING_RATE,
        weights_file: str = WEIGHTS_FILE,
        backup_dir: str = BACKUP_DIR,
        auto_save_init: bool = True,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_layers = list(hidden_layers)
        self.output_dim = int(output_dim)
        self.lr = float(lr)
        self.weights_file = weights_file
        self.backup_dir = backup_dir
        self.auto_save_init = auto_save_init

        self.layer_sizes = [self.input_dim] + self.hidden_layers + [self.output_dim]
        self.weights, self.biases = self.load_or_initialize_weights()

    # --- Activation Functions ---
    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))

    @staticmethod
    def _d_sigmoid(x: np.ndarray) -> np.ndarray:
        return x * (1.0 - x)

    # --- Weight Validation, Persistence & Backups ---
    def _initialize_random_parameters(
        self, seed: int | None = RANDOM_SEED
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        rng = np.random.default_rng(seed)
        weights = [
            rng.normal(0.0, 0.1, size=(self.layer_sizes[i], self.layer_sizes[i + 1]))
            for i in range(len(self.layer_sizes) - 1)
        ]
        biases = [
            np.zeros((1, self.layer_sizes[i + 1]), dtype=float)
            for i in range(len(self.layer_sizes) - 1)
        ]
        return weights, biases

    def _validate_parameters(
        self, weights: list[np.ndarray], biases: list[np.ndarray]
    ) -> None:
        expected_layers = len(self.layer_sizes) - 1
        if len(weights) != expected_layers or len(biases) != expected_layers:
            raise ValueError(
                f"Expected {expected_layers} weight/bias layers for {self.layer_sizes}"
            )
        for i, (w, b) in enumerate(zip(weights, biases)):
            expected_w = (self.layer_sizes[i], self.layer_sizes[i + 1])
            expected_b = (1, self.layer_sizes[i + 1])
            if w.shape != expected_w:
                raise ValueError(
                    f"Weight layer {i} shape {w.shape} does not match {expected_w}"
                )
            if b.shape != expected_b:
                raise ValueError(
                    f"Bias layer {i} shape {b.shape} does not match {expected_b}"
                )
            if not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
                raise ValueError(f"Non-finite values in layer {i}")

    def load_or_initialize_weights(
        self, filepath: str | None = None
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        target_file = filepath if filepath else self.weights_file

        if target_file and os.path.exists(target_file):
            with open(target_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            weights, biases = self.parse_weights_dict(data)
            print(
                f"[+] Loaded weights from '{target_file}' "
                f"(Saved: {data.get('timestamp', 'N/A')})"
            )
            return weights, biases

        weights, biases = self._initialize_random_parameters(RANDOM_SEED)
        if self.auto_save_init and target_file:
            print(f"[!] '{target_file}' not found. Initializing new parameters...")
            self.save_weights(weights, biases)
        return weights, biases

    def parse_weights_dict(
        self, data: dict[str, Any]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not isinstance(data, dict):
            raise ValueError("Weights payload must be a JSON object")
        if "weights" not in data or "biases" not in data:
            raise ValueError("Weights payload must contain 'weights' and 'biases'")

        arch = data.get("architecture")
        if arch is not None and list(arch) != self.layer_sizes:
            raise ValueError(
                f"Architecture mismatch: got {arch}, expected {self.layer_sizes}"
            )

        weights = [np.array(w, dtype=float) for w in data["weights"]]
        biases = [np.array(b, dtype=float) for b in data["biases"]]
        self._validate_parameters(weights, biases)
        return weights, biases

    def import_dict(self, data: dict[str, Any]) -> None:
        weights, biases = self.parse_weights_dict(data)
        self.weights = weights
        self.biases = biases

    def export_dict(self) -> dict[str, Any]:
        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "architecture": list(self.layer_sizes),
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }

    def reset_weights(self, seed: int | None = None) -> None:
        if self.weights_file and os.path.exists(self.weights_file):
            try:
                self.weights, self.biases = self.load_or_initialize_weights(
                    self.weights_file
                )
                return
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        self.weights, self.biases = self._initialize_random_parameters(seed)

    def save_weights(
        self,
        weights: list[np.ndarray] | None = None,
        biases: list[np.ndarray] | None = None,
    ) -> None:
        weights = weights if weights is not None else self.weights
        biases = biases if biases is not None else self.biases

        payload = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "architecture": list(self.layer_sizes),
            "weights": [w.tolist() for w in weights],
            "biases": [b.tolist() for b in biases],
        }

        parent = os.path.dirname(self.weights_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.weights_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

        os.makedirs(self.backup_dir, exist_ok=True)
        backup_path = os.path.join(
            self.backup_dir,
            f"weights_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        )
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

        print(
            f"[+] Saved weights to '{self.weights_file}' and backup: '{backup_path}'"
        )

    def rollback(self, backup_filepath: str) -> None:
        """Restores model parameters from a specific backup file."""
        self.weights, self.biases = self.load_or_initialize_weights(
            filepath=backup_filepath
        )
        self.save_weights()
        print(f"[+] Model rolled back to '{backup_filepath}'")

    # --- Forward & Backward Pass ---
    def forward(self, X: np.ndarray) -> list[np.ndarray]:
        activations = [X]
        layer_input = X

        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            layer_input = self._sigmoid(np.dot(layer_input, w) + b)
            activations.append(layer_input)

        output = self._sigmoid(
            np.dot(layer_input, self.weights[-1]) + self.biases[-1]
        )
        activations.append(output)
        return activations

    def online_step(
        self, X: np.ndarray, Y_target: np.ndarray, lr: float | None = None
    ) -> float:
        """Single online forward + backpropagation update step; returns MAE loss."""
        step_lr = self.lr if lr is None else float(lr)
        activations = self.forward(X)

        error = Y_target - activations[-1]
        delta = error * self._d_sigmoid(activations[-1])
        deltas = [delta]

        for i in range(len(self.weights) - 2, -1, -1):
            delta = deltas[-1].dot(self.weights[i + 1].T) * self._d_sigmoid(
                activations[i + 1]
            )
            deltas.append(delta)
        deltas.reverse()

        for i in range(len(self.weights)):
            self.weights[i] += step_lr * activations[i].T.dot(deltas[i])
            self.biases[i] += step_lr * np.sum(deltas[i], axis=0, keepdims=True)

        return float(np.mean(np.abs(error)))

    def train(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        Y_val: np.ndarray | None = None,
        epochs: int = EPOCHS,
    ) -> None:
        print("\n--- Training Started ---")
        log_every = max(1, epochs // 5)
        for epoch in range(1, epochs + 1):
            self.online_step(X_train, Y_train)

            if epoch % log_every == 0 or epoch == epochs:
                tr_acc, tr_loss = self.evaluate(X_train, Y_train)
                val_info = ""
                if X_val is not None and Y_val is not None:
                    v_acc, v_loss = self.evaluate(X_val, Y_val)
                    val_info = f" | Val Loss: {v_loss:.5f} (Acc: {v_acc:.1f}%)"
                print(
                    f"Epoch {epoch:5d}/{epochs} | Train Loss: {tr_loss:.5f} "
                    f"(Acc: {tr_acc:.1f}%){val_info}"
                )

        self.save_weights()

    def evaluate(self, X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
        """Calculates accuracy and Mean Absolute Error (MAE)."""
        if len(X) == 0:
            return 0.0, 0.0
        preds = self.forward(X)[-1]
        loss = float(np.mean(np.abs(Y - preds)))

        if Y.ndim > 1 and Y.shape[1] > 1:
            acc = float(
                np.mean(np.argmax(preds, axis=1) == np.argmax(Y, axis=1)) * 100.0
            )
        else:
            acc = float(np.mean(np.round(preds) == Y) * 100.0)

        return acc, loss

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns raw output activations for new inputs."""
        return self.forward(X)[-1]


# =====================================================================
# DATASET HELPERS
# =====================================================================
def preprocess_dataset(
    X: np.ndarray,
    Y: np.ndarray,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
):
    min_v, max_v = np.min(X, axis=0), np.max(X, axis=0)
    denom = np.where((max_v - min_v) == 0, 1, max_v - min_v)
    X_norm = (X - min_v) / denom

    np.random.seed(seed)
    idx = np.arange(len(X_norm))
    np.random.shuffle(idx)

    split = int(len(X_norm) * (1 - test_ratio))
    return (
        X_norm[idx[:split]],
        X_norm[idx[split:]],
        Y[idx[:split]],
        Y[idx[split:]],
        min_v,
        max_v,
    )


if __name__ == "__main__":
    dummy_X = np.random.uniform(0, 100, size=(20, INPUT_SIZE))
    dummy_Y = np.eye(OUTPUT_SIZE)[np.random.choice(OUTPUT_SIZE, size=20)]

    X_tr, X_val, Y_tr, Y_val, min_vals, max_vals = preprocess_dataset(
        dummy_X, dummy_Y
    )

    model = NeuralNetwork(
        input_dim=INPUT_SIZE,
        hidden_layers=HIDDEN_LAYERS,
        output_dim=OUTPUT_SIZE,
        lr=LEARNING_RATE,
    )
    model.train(X_tr, Y_tr, X_val, Y_val, epochs=200)

    sample_raw = np.array([[15.0, 32.1, 8.5, 42.0, 10.0, -5.0]])
    sample_norm = (sample_raw - min_vals) / np.where(
        (max_vals - min_vals) == 0, 1, max_vals - min_vals
    )
    predictions = model.predict(sample_norm)
    print("\n--- Inference ---")
    print("Raw Predictions:", predictions)
    print("Predicted Class Index:", np.argmax(predictions))
