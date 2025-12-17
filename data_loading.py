import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from logger import get_logger
logger = get_logger()
class DataLoading:
     def __init__(self,path):
        self.path=path
     def load_data(self):
         try:
             logger.info("Dataloading started")
             df=pd.read_csv(self.path)
             logger.info(f"Data loaded successfully with shape{df.shape}")
             return df
         except Exception as e:

            er_ty,er_msg,er_line = sys.exc_info()
            logger.info(f"Error in Line no : {er_line.tb_lineno} : due to {er_msg}")
