from src.models.linear_regression import LinearRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.models.lightgbm_model import LightGBMModel

MODELS = {
    "Linear Regression": LinearRegressionModel(),
    "Random Forest": RandomForestModel(),
    "XGBoost": XGBoostModel(),
    "LightGBM": LightGBMModel(),
}