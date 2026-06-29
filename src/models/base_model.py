from abc import ABC, abstractmethod


class BaseModel(ABC):
    """
    Base class for all forecasting models.
    """

    @abstractmethod
    def train(self, X_train, y_train):
        pass

    @abstractmethod
    def predict(self, X_test):
        pass

    @abstractmethod
    def save(self, path):
        pass

    @classmethod
    @abstractmethod
    def load(cls, path):
        pass

    @abstractmethod
    def evaluate(self, X_test, y_test):
        pass