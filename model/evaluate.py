from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def calculate_rmse(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    return np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))

def calculate_mae(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    return mean_absolute_error(y_true_clean, y_pred_clean)
