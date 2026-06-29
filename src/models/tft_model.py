import lightning.pytorch as pl

from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss


class TFTModel:

    def __init__(self, training_dataset):

        self.model = TemporalFusionTransformer.from_dataset(
            training_dataset,
            learning_rate=0.001,
            hidden_size=16,
            attention_head_size=4,
            dropout=0.1,
            hidden_continuous_size=8,
            loss=QuantileLoss(),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )

    def train(
        self,
        train_dataloader,
        val_dataloader,
        max_epochs=20,
    ):

        trainer = pl.Trainer(
            max_epochs=max_epochs,
            accelerator="auto",
            devices=1,
        )

        trainer.fit(
            self.model,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )

        return trainer

    def predict(self, dataloader):

        return self.model.predict(dataloader)

    def save(self, path):

        trainer = pl.Trainer()

        trainer.save_checkpoint(path)