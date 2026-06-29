import time
import pandas as pd

from src.models.model_registry import MODELS
from src.experiment_tracker import ExperimentTracker

def benchmark_models(X_train, X_test, y_train, y_test):
    results = []
    tracker = ExperimentTracker()

    for model_name, model in MODELS.items():

        start = time.time()

        model.train(X_train, y_train)

        training_time = time.time() - start

        metrics = model.evaluate(X_test, y_test)

        model.save(
            f"models/{model_name.lower().replace(' ', '_')}.pkl"
        )

        results.append(
            {
                "Model": model_name,
                "Training Time (s)": round(training_time, 4),
                **metrics,
            }
        )
        tracker.log(results[-1])
    results = pd.DataFrame(results)

    results.to_csv(
        "results/model_comparison.csv",
        index=False,
    )

    return results