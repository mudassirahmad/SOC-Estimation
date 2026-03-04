import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from scipy.interpolate import interp1d

def encode_scenario(real_world_data):
    '''
    encoding of load profiles or scenarios. Not applicable for standalone file
    '''
    encoder = OneHotEncoder(sparse_output=False)
    scenario_encoded = encoder.fit_transform(real_world_data[['Scenario_ID']])
    scenario_df = pd.DataFrame(scenario_encoded, columns=encoder.categories_[0])
    return pd.concat([real_world_data.reset_index(drop=True), scenario_df.reset_index(drop=True)], axis=1)

def derive_features(df, ocv_soc, scenario_select, voltage='Voltage', current='Current_inv'):
    '''
    voltage and current are column names for voltage and current in the provided test.xlsx.
    Defaults are 'Voltage' and 'Current'
    '''
    
    if voltage != 'Voltage':
        df['Voltage'] = df[voltage]
    if current != 'Current_inv':
        df['Current_inv'] = df[current]
    
    
    charge_data = ocv_soc['charge'][1:]
    discharge_data = ocv_soc['discharge'][1:]

    ocv_interpolator_charge = interp1d(charge_data['SOC_charge'], charge_data['OCV_charge'], kind='linear', fill_value="extrapolate")
    ocv_interpolator_discharge = interp1d(discharge_data['SOC_discharge'], discharge_data['OCV_discharge'], kind='linear', fill_value="extrapolate")

    df['OCV_std_charge'] = df['SOC_true'].apply(ocv_interpolator_charge)
    df['OCV_std_discharge'] = df['SOC_true'].apply(ocv_interpolator_discharge)

    df['Voltage_diff'] = df[voltage].diff()
    df['Current_diff'] = df[current].diff()
    df['Resistance'] = df['Voltage_diff'] / (df['Current_diff'] + 1e-6)
    df['Voltage_ma'] = df[voltage].rolling(window=5).mean()
    
    df[['S1', 'S2', 'S3', 'S4']] = 0
    
    if scenario_select != 'generic':
        df[scenario_select] = 1
    
    df = df[['Voltage', 'Current_inv', 'Temp', 'OCV_std_charge', 'OCV_std_discharge', 'Resistance', 'Voltage_ma', 'S1', 'S2', 'S3', 'S4', 'SOC_true', 'SOC_Calc', 'Error']]

    return df
