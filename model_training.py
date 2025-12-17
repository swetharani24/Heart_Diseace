import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from logger import get_logger
import os
import pickle
from logger import get_logger
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

logger = get_logger()

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

class ModelTraining:

    def train_knn(self, X_train, y_train):
        logger.info("KNN training started")

        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train, y_train)

        knn_path = os.path.join(MODEL_DIR, "knn_model.pkl")
        with open(knn_path, "wb") as f:
            pickle.dump(knn, f)

        logger.info(f"KNN model saved at {knn_path}")
        return knn

    def train_naive_bayes(self, X_train, y_train):
        logger.info("Naive Bayes training started")

        nb = GaussianNB()
        nb.fit(X_train, y_train)

        nb_path = os.path.join(MODEL_DIR, "nb_model.pkl")
        with open(nb_path, "wb") as f:
            pickle.dump(nb, f)

        logger.info(f"Naive Bayes model saved at {nb_path}")
        return nb
