from sklearn.preprocessing import MinMaxScaler
import numpy as np

def scale_data(data):
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    return data_scaled, scaler

def inverse_scale(data, scaled_label, predictions):
    # filtered_data = [x for x in scaled_data['SOC_true'].values if isinstance(x, float) and not np.isnan(x)]
    max_value = np.max(data['SOC_true'].values)
    min_value = np.min(data['SOC_true'].values)
    pred_res = predictions.flatten() * (max_value - min_value) + min_value
    y_test_res = scaled_label * (max_value - min_value) + min_value
    
    return pred_res, y_test_res, max_value, min_value
