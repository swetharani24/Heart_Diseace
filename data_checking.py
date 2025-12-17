import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from logger import get_logger

logger = get_logger()

class DataChecking:
    def check_data(self, df):
        logger.info("Data checking started")

        if df.isnull().sum().sum() > 0:
            logger.warning("Missing values found")
        else:
            logger.info("No missing values found")

        logger.info("Data checking completed")
        return df   # ✅ THIS IS THE FIX
