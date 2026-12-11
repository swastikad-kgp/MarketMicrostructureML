import torch
import numpy as np
import argparse
from pathlib import Path

from cnn_lstm_model import CNNLSTMModel


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--horizon",
        type=int,
        choices=[10, 20, 30, 50, 100],
        default=10
    )

    parser.add_argument(
        "--input",
        type=str,
        default=None
    )

    args = parser.parse_args()

    if args.horizon == 10:
        filename = "cnn_lstm_best.pt"
    else:
        filename = f"cnn_lstm_h{args.horizon}_best.pt"

    checkpoint = ROOT / "models" / filename

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CNNLSTMModel().to(device)

    state = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    if args.input is None:

        torch.manual_seed(42)
        X = torch.randn(1, 100, 40)

        print("Using synthetic demonstration data.")
        print("Not a real market prediction.")

    else:

        data = np.load(args.input, allow_pickle=False)

        if data.shape != (100, 40):
            raise ValueError("Expected input shape (100, 40)")

        if not np.isfinite(data).all():
            raise ValueError("Input contains invalid values")

        X = torch.tensor(
            data,
            dtype=torch.float32
        ).unsqueeze(0)

    X = X.to(device)

    with torch.inference_mode():

        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    probabilities = probabilities[0].cpu().numpy()

    print("\nDevice:", device)
    print("Prediction horizon:", args.horizon, "events")
    print("Checkpoint:", filename)

    for i, probability in enumerate(probabilities):
        print(f"Class {i}: {probability:.2%}")

    print("\nPredicted class:", probabilities.argmax())
    print("Confidence:", f"{probabilities.max():.2%}")


if __name__ == "__main__":
    main()