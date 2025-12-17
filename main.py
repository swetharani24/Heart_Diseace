import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_loading import DataLoading
from data_checking import DataChecking
from data_preprocessing import DataPreprocessing
from model_evaluation import ModelEvaluation
from logger import get_logger
from model_training import ModelTraining
from prediction import HeartDiseasePrediction


logger = get_logger()

DATA_PATH = "heart.csv"

def main():
    logger.info("ML pipeline started")

    # 1️⃣ Data Loading
    data_loader = DataLoading(DATA_PATH)
    df = data_loader.load_data()
    logger.info("Data loaded successfully")

    # 2️⃣ Data Checking
    df = DataChecking().check_data(df)

    logger.info("ML pipeline finished successfully")
    X_train, X_test, y_train, y_test = DataPreprocessing().process(df)
    trainer = ModelTraining()
    knn_model = trainer.train_knn(X_train,y_train)
    nb_model = trainer.train_naive_bayes(X_train,y_train)
    evaluator = ModelEvaluation()
    knn_acc = evaluator.evaluate(knn_model,X_test,y_test)
    nb_acc = evaluator.evaluate(nb_model, X_test, y_test)
    predictor = HeartDiseasePrediction()
    logger.info(f"KNN Accuracy : {knn_acc}")
    logger.info(f"Naive Bayes Accuracy : {nb_acc}")
    logger.info("ML pipeline completed successfully")



    return df

if __name__ == "__main__":
    main()
