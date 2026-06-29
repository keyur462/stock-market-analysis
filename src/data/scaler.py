from sklearn.preprocessing import MinMaxScaler


class DataScaler:

    def __init__(self):
        self.scaler = MinMaxScaler()

    def fit_transform(self, X):
        return self.scaler.fit_transform(X)

    def transform(self, X):
        return self.scaler.transform(X)

    def inverse_transform(self, X):
        return self.scaler.inverse_transform(X)