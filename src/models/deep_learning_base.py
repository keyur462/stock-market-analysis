from abc import ABC, abstractmethod
import torch


class DeepLearningBase(ABC):

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    @abstractmethod
    def build_model(self):
        pass

    @abstractmethod
    def train(self, train_loader, val_loader):
        pass

    @abstractmethod
    def predict(self, test_loader):
        pass

    @abstractmethod
    def save(self, path):
        pass

    @classmethod
    @abstractmethod
    def load(cls, path):
        pass