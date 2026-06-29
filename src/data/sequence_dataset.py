import torch
from torch.utils.data import Dataset, DataLoader


class StockDataset(Dataset):
    """
    PyTorch Dataset for stock market sequences.
    """

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def create_dataloader(
    X,
    y,
    batch_size=32,
    shuffle=False,
):
    dataset = StockDataset(X, y)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )