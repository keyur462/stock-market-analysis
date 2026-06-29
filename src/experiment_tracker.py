from pathlib import Path
import pandas as pd


class ExperimentTracker:

    def __init__(self):
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)

        self.file_path = self.results_dir / "experiment_history.csv"

    def log(self, result: dict):

        if self.file_path.exists():
            history = pd.read_csv(self.file_path)
            history = pd.concat(
                [history, pd.DataFrame([result])],
                ignore_index=True,
            )
        else:
            history = pd.DataFrame([result])

        history.to_csv(self.file_path, index=False)

        return history