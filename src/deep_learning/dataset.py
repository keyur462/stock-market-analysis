from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer


class TFTDatasetBuilder:

    def __init__(
        self,
        encoder_length=30,
        prediction_length=1,
    ):
        self.encoder_length = encoder_length
        self.prediction_length = prediction_length

    def build(self, dataframe):

        training_cutoff = (
            dataframe["time_idx"].max()
            - self.prediction_length
        )

        training = TimeSeriesDataSet(
            dataframe[dataframe.time_idx <= training_cutoff],

            time_idx="time_idx",

            target="target",

            group_ids=["group_id"],

            max_encoder_length=self.encoder_length,

            max_prediction_length=self.prediction_length,

            static_categoricals=["group_id"],

            time_varying_known_reals=[
                "time_idx",
            ],

            time_varying_unknown_reals=[
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
                "target",
            ],

            target_normalizer=GroupNormalizer(
                groups=["group_id"]
            ),

            add_relative_time_idx=True,

            add_target_scales=True,

            add_encoder_length=True,
        )

        validation = TimeSeriesDataSet.from_dataset(
            training,
            dataframe,
            predict=True,
            stop_randomization=True,
        )

        return training, validation