import torch
import torch.nn as nn

from src.models.deep_learning_base import DeepLearningBase
from src.utils.trainer import Trainer


class LSTMNetwork(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.dropout = nn.Dropout(0.2)

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        output = self.dropout(output)

        return self.fc(output)


class LSTMModel(DeepLearningBase):

    def __init__(self, input_size):

        super().__init__()

        self.model = LSTMNetwork(input_size).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=0.001,
        )

        self.criterion = nn.MSELoss()

        self.trainer = Trainer(
            self.model,
            self.optimizer,
            self.criterion,
            self.device,
        )

    def build_model(self):
        return self.model

    def train(
        self,
        train_loader,
        val_loader=None,
        epochs=20,
    ):

        for epoch in range(epochs):

            loss = self.trainer.train_epoch(train_loader)

            print(
                f"Epoch {epoch+1}/{epochs} | Loss: {loss:.4f}"
            )

    def predict(self, test_loader):

        self.model.eval()

        predictions = []

        with torch.no_grad():

            for X_batch, _ in test_loader:

                X_batch = X_batch.to(self.device)

                pred = self.model(X_batch)

                predictions.extend(
                    pred.cpu().numpy().flatten()
                )

        return predictions

    def save(self, path):

        torch.save(
            self.model.state_dict(),
            path,
        )

    @classmethod
    def load(cls, path):

        raise NotImplementedError(
            "Will implement later."
        )