"""商品出口额预测模块。"""
from .model_core import train_random_forest

TARGET = "商品出口额_USD"

def run(data, **params):
    return train_random_forest(data, TARGET, **params)
