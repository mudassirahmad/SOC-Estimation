import pickle
import pandas as pd
import os

def prepare_ocv_soc_data():
    
    df = pd.read_excel(os.path.join('raw_data', '1. OCV_SOC_Data/Cha_Dis_OCV_SOC_Data.xlsx'))
    df = df[['Charging OCV curve', 'Unnamed: 2', 'Discharging OCV curve', 'Unnamed: 5']]
    df = df.rename(columns={'Charging OCV curve': 'SOC_charge', 'Unnamed: 2': 'OCV_charge', 'Discharging OCV curve': 'SOC_discharge', 'Unnamed: 5': 'OCV_discharge'})
    ocv_soc = {'charge': df[['SOC_charge', 'OCV_charge']], 'discharge': df[['SOC_discharge', 'OCV_discharge']]}
        
    return ocv_soc

def prepare_hppc_data():
    
    df2 = pd.read_excel(os.path.join('raw_data', '2. HPPC_Data\EVE_HPPC_1_25degree_CHG-injectionTemplate.xlsx'))
    df3 = pd.read_excel(os.path.join('raw_data', '2. HPPC_Data\EVE_HPPC_1_25degree_DSG-injectionTemplate.xlsx'))
    df2 = df2.drop(['Unnamed: 4'], axis=1)
    df3 = df3.drop(['Unnamed: 4'], axis=1)
    df2.columns = df2.iloc[1].values
    df3.columns = df3.iloc[1].values
    df2 = df2[3:].reset_index(drop=True)
    df3 = df3[3:].reset_index(drop=True)
    hppc = {'charge': df2, 'discharge': df3}
    
    return hppc

# Only used for the provided folder structure
def prepare_rwop_data():

    rwop = {}
    data_path = os.path.join(os.getcwd(), 'raw_data', '3. Real_World_Operational_Data')
    for folder in os.listdir(data_path):
        for file in os.listdir(os.path.join(data_path, folder)):
            if (file.endswith('.xlsx')) & (not file.startswith('~')):
                lp = file.split('_')[1]
                df = pd.read_excel(os.path.join(data_path, folder, file))
                df = df.drop(['Unnamed: 7'], axis=1)
                df.columns = df.iloc[1].values
                df = df[3:]
                if lp not in rwop:
                    rwop[lp] = df
                else:
                    rwop[lp] = pd.concat([rwop[lp], df], axis=0).reset_index(drop=True)
                    rwop[lp]['Step'] = rwop[lp].index
                    
    return rwop

def convert_individual_values_to_float(df):
    def convert_if_str(value):
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return float('nan')
        return value

    return df.applymap(convert_if_str)


## Considering the file formatting to be exactly the same as the ones given as real world operational data files

def process_input_file(file_path='test.xlsx'):
    
    if file_path.endswith('.pkl'):
        with open(file_path, 'rb') as f:
            df = pickle.load(f)
    
    else:        
        df = pd.read_excel(file_path)
        df = df.drop(['Unnamed: 7'], axis=1)
        df.columns = df.iloc[1].values
        df = df[3:]
        
    df = convert_individual_values_to_float(df)

    return df


#def process_input_file(file_path='test2.pkl'):
#   
    
    df = pd.read_excel(file_path)
    df = df.drop(['Unnamed: 7'], axis=1)
    df.columns = df.iloc[1].values
    df = df[3:]
    df = convert_individual_values_to_float(df)
    
    return df

