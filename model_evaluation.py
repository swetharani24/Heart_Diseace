import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score


from logger import get_logger
logger = get_logger()
class ModelEvaluation:
    def evaluate(self,model,X_test,y_test):
        logger.info("evaluating model")
        predictions=model.predict(X_test)
        accuracy = accuracy_score(y_test,predictions)
        logger.info(f"Model accuracy ;{accuracy}")
        return accuracy