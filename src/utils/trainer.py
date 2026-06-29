import torch


class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        device,
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def train_epoch(self, dataloader):

        self.model.train()

        total_loss = 0

        for X_batch, y_batch in dataloader:

            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device).view(-1, 1)

            predictions = self.model(X_batch)

            loss = self.criterion(
                predictions,
                y_batch,
            )

            self.optimizer.zero_grad()

            loss.backward()

            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(dataloader)

    def validate(self, dataloader):

        self.model.eval()

        total_loss = 0

        with torch.no_grad():

            for X_batch, y_batch in dataloader:

                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device).view(-1, 1)

                predictions = self.model(X_batch)

                loss = self.criterion(
                    predictions,
                    y_batch,
                )

                total_loss += loss.item()

        return total_loss / len(dataloader)