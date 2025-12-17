import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from logger import get_logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = get_logger()

class DataPreprocessing:
    def process(self, df):
        logger.info("Data preprocessing started")

        X = df.drop("target", axis=1)
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        scaler = StandardScaler()

        # ✅ PASS DATA INTO fit_transform
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        logger.info("Data preprocessing completed")
        return X_train, X_test, y_train, y_test
