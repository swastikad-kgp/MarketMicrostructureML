import torch
import torch.nn as nn


class LSTMModel(nn.Module):

    def __init__(self, input_size=40, hidden_size=64,
                 num_layers=2, num_classes=3):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        self.dropout = nn.Dropout(0.2)

        self.fc = nn.Linear(
            hidden_size,
            num_classes
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.dropout(out)

        out = self.fc(out)

        return out


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = LSTMModel().to(device)

    print("Device:", device)
    print("\nModel architecture:\n")
    print(model)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)

    X = torch.randn(128, 100, 40).to(device)

    output = model(X)

    print("Input shape:", X.shape)
    print("Output shape:", output.shape)

    probabilities = torch.softmax(output, dim=1)

    print("\nSample prediction probabilities:")
    print(probabilities[0].detach().cpu())

    assert output.shape == (128, 3)

    assert torch.isfinite(output).all()

    print("\nLSTM model checks passed.")