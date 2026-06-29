import joblib

from xgboost import XGBRegressor

from src.metrics import calculate_metrics
from src.models.base_model import BaseModel


class XGBoostModel(BaseModel):

    def __init__(self):
        self.model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            objective="reg:squarederror",
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)

    def save(self, path):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path):
        instance = cls()
        instance.model = joblib.load(path)
        return instance

    def evaluate(self, X_test, y_test):
        predictions = self.predict(X_test)
        return calculate_metrics(y_test, predictions)