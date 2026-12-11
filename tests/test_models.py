import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from lstm_model import LSTMModel
from cnn_lstm_model import CNNLSTMModel


class TestModels(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.X = torch.randn(4, 100, 40)
        self.y = torch.tensor([0, 1, 2, 1])

        self.models = [LSTMModel, CNNLSTMModel]

    def test_output_shape(self):

        for model_class in self.models:

            model = model_class()
            output = model(self.X)

            self.assertEqual(output.shape, (4, 3))

    def test_finite_outputs(self):

        for model_class in self.models:

            model = model_class()
            output = model(self.X)

            self.assertTrue(
                torch.isfinite(output).all().item()
            )

    def test_probabilities(self):

        for model_class in self.models:

            model = model_class()

            probabilities = torch.softmax(
                model(self.X), dim=1
            )

            torch.testing.assert_close(
                probabilities.sum(dim=1),
                torch.ones(4)
            )

    def test_backward_pass(self):

        for model_class in self.models:

            model = model_class()

            criterion = nn.CrossEntropyLoss()

            output = model(self.X)
            loss = criterion(output, self.y)

            self.assertTrue(torch.isfinite(loss).item())

            loss.backward()

            for parameter in model.parameters():

                if parameter.requires_grad:

                    self.assertIsNotNone(parameter.grad)

                    self.assertTrue(
                        torch.isfinite(parameter.grad).all().item()
                    )

    def test_parameter_update(self):

        for model_class in self.models:

            model = model_class()

            optimizer = torch.optim.Adam(
                model.parameters(), lr=0.001
            )

            before = [
                p.detach().clone()
                for p in model.parameters()
            ]

            optimizer.zero_grad()

            loss = nn.CrossEntropyLoss()(
                model(self.X), self.y
            )

            loss.backward()
            optimizer.step()

            changed = any(
                not torch.equal(old, new)
                for old, new in zip(
                    before, model.parameters()
                )
            )

            self.assertTrue(changed)

    def test_checkpoint_loading(self):

        root = Path(__file__).resolve().parents[1]

        checkpoints = [
            (LSTMModel, "lstm_best.pt"),
            (CNNLSTMModel, "cnn_lstm_best.pt"),
            (CNNLSTMModel, "cnn_lstm_h20_best.pt"),
            (CNNLSTMModel, "cnn_lstm_h30_best.pt"),
            (CNNLSTMModel, "cnn_lstm_h50_best.pt"),
            (CNNLSTMModel, "cnn_lstm_h100_best.pt")
        ]

        for model_class, filename in checkpoints:

            with self.subTest(checkpoint=filename):

                model = model_class()

                state = torch.load(
                    root / "models" / filename,
                    map_location="cpu",
                    weights_only=True
                )

                model.load_state_dict(state)
                model.eval()

                with torch.no_grad():
                    output = model(self.X)

                self.assertEqual(output.shape, (4, 3))

                self.assertTrue(
                    torch.isfinite(output).all().item()
                )


if __name__ == "__main__":
    unittest.main()