import time
import pandas as pd

from src.experiment_tracker import ExperimentTracker


def benchmark_deep_learning(
    model,
    train_loader,
    test_loader,
    model_name,
):

    tracker = ExperimentTracker()

    start = time.time()

    model.train(train_loader)

    training_time = time.time() - start

    predictions = model.predict(test_loader)

    results = {
        "Model": model_name,
        "Training Time (s)": round(training_time, 4),
    }

    tracker.log(results)

    pd.DataFrame([results]).to_csv(
        f"results/{model_name.lower()}_results.csv",
        index=False,
    )

    return results