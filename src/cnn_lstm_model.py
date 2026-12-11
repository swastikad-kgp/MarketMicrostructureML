import torch
import torch.nn as nn


class CNNLSTMModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(1, 16, kernel_size=(1, 2),
                      stride=(1, 2)),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.01),

            nn.Conv2d(16, 32, kernel_size=(1, 2),
                      stride=(1, 2)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01),

            nn.Conv2d(32, 32, kernel_size=(3, 1),
                      padding=(1, 0)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.01),

            nn.Conv2d(32, 64, kernel_size=(1, 10)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01)
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(64, 3)

    def forward(self, x):

        x = x.unsqueeze(1)

        x = self.cnn(x)

        x = x.squeeze(-1)
        x = x.transpose(1, 2).contiguous()

        x, _ = self.lstm(x)

        x = x[:, -1, :]
        x = self.dropout(x)

        return self.fc(x)


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CNNLSTMModel().to(device)

    print("Device:", device)
    print("\nModel architecture:")
    print(model)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)

    sample = torch.randn(128, 100, 40).to(device)

    model.eval()

    with torch.no_grad():
        output = model(sample)
        probabilities = torch.softmax(output, dim=1)

    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Sample probabilities:", probabilities[0])

    assert output.shape == (128, 3)
    assert torch.isfinite(output).all()

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(128, device=device),
        atol=1e-6
    )

    print("\nCNN-LSTM model checks passed.")