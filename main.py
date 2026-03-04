import pandas as pd
import numpy as np
from data.data_loader import process_input_file, prepare_hppc_data, prepare_ocv_soc_data
from data.preprocess import encode_scenario, derive_features
from data.scaling import scale_data, inverse_scale
from model.lstm_model import create_lstm_model, save_model, load_trained_model
from model.evaluate import calculate_rmse, calculate_mae
from model.sequence import create_sequences

# Load and preprocess test data

test_data = process_input_file('test2.pkl')
ocv_soc = prepare_ocv_soc_data()
hppc = prepare_hppc_data()

# Select scenario or evaluate multiple
scenario_select = input('Enter the appropriate load profile. Choose one from the following: [S1, S2, S3, S4, generic]: ')

model = load_trained_model('soc_model.h5')

if scenario_select == 'generic'
    best_rmse = float('inf')
    best_predictions = None
    scenarios = ['S1', 'S2', 'S3', 'S4']
    
    for scenario in scenarios:
        test_data_scenario = derive_features(test_data.copy(), ocv_soc, scenario, 'Voltage', 'Current_inv')
        test_data_scaled, scaler = scale_data(test_data_scenario)
        X_test, y_test = create_sequences(test_data_scaled, seq_length=50)
        predictions = model.predict(X_test)
        predictions_rescaled, target_rescaled, max, min = inverse_scale(test_data, y_test, predictions)
        
        rmse = calculate_rmse(target_rescaled, predictions_rescaled)
        
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_predictions = predictions_rescaled
            best_scenario = scenario
    
    test_data['SOC_Calc'][50:] = best_predictions
else:
    test_data = derive_features(test_data, ocv_soc, scenario_select, 'Voltage', 'Current_inv')
    test_data_scaled, scaler = scale_data(test_data)
    X_test, y_test = create_sequences(test_data_scaled, seq_length=50)
    predictions = model.predict(X_test)
    predictions_rescaled, target_rescaled, max, min = inverse_scale(test_data, y_test, predictions)
    
    test_data['SOC_Calc'][50:] = predictions_rescaled

# Calculate error
test_data['Error'] = np.abs(test_data['SOC_true'] - test_data['SOC_Calc'])
print(max, min)
print(test_data['Error'].mean())
# Save predictions to out.csv
output_df = test_data[['Voltage', 'Current_inv', 'SOC_true', 'SOC_Calc', 'Error', 'Temp']]
output_df.to_csv('out.csv', index=False)
