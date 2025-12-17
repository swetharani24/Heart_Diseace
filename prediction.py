import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from logger import get_logger

logger = get_logger()

class HeartDiseasePrediction:

    def predict_knn(self, input_features):
        logger.info("Predicting using KNN model")

        model = joblib.load("models/knn_model.pkl")
        input_array = np.array(input_features).reshape(1, -1)

        return model.predict(input_array)[0]

    def predict_nb(self, input_features):
        logger.info("Predicting using Naive Bayes model")

        model = joblib.load("models/nb_model.pkl")
        input_array = np.array(input_features).reshape(1, -1)

        return model.predict(input_array)[0]
