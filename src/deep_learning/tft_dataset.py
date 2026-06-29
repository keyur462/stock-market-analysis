from pytorch_forecasting import TimeSeriesDataSet


def create_tft_dataset(
    data,
    max_encoder_length=30,
    max_prediction_length=1,
):

    training = TimeSeriesDataSet(
        data,
        time_idx="time_idx",
        target="target",
        group_ids=["group_id"],

        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,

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
    )

    return training