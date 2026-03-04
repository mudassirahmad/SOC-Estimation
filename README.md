# SOC_estimation

## Overview
This project aims to estimate the State of Charge (SOC) of batteries using machine learning techniques, specifically an LSTM-based model, with additional feature engineering for better accuracy. The project processes data from experimental and real-world sources to train and validate the SOC prediction model.

## Data Description
1. **OCV_SOC Data**: Contains experimental data for charging and discharging SOC-OCV curves.
2. **HPPC Data**: Provides insights into battery resistance and other electrical properties for charging and discharging phases.
3. **Real-World Operational Data**: Time-series data from various load profiles (S1 to S4) used for training and testing.

## Preprocessing Steps
- Data loaded from Excel files and cleaned.
- Feature engineering:
  - Added columns like `Voltage_diff`, `Current_diff`, `Resistance`, and `Voltage_ma` for richer input features.
  - Applied OCV interpolation for `OCV_std_charge` and `OCV_std_discharge`.
- MinMax scaling was used for normalization.

## Model Architecture
- **LSTM Neural Network**:
  - Sequential model with two LSTM layers (64 and 32 units).
  - Dropout layers for regularization.
  - Dense output layer for SOC prediction.
- **Loss Function**: Mean Squared Error.
- **Optimizer**: Adam.

## Training and Evaluation
- **Sliding Window Approach**: Used to create sequences for time-series input.
- **Training/Validation Split**: 80%-20% split.
- **Metrics**: RMSE and MAE were used to evaluate the model's performance.

## How to Run the Project
1. Clone this repository:
    ```bash
    git clone https://github.com/marsalann/SOC-estimation.git
    cd soc-estimation
    ```
2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3. Run the main script to generate predictions:
    ```bash
    # Run main.py to predict SOC for the test dataset and output the results
    python main.py
    ```


## Results
Training Performance: RMSE and MAE evaluated the training and test sets.

Final Model: Saved as soc_model.h5 for reuse.
