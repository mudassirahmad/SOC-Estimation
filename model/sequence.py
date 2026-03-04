import numpy as np

def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length, :-3])
        y.append(data[i + seq_length, -3])
    return np.array(X), np.array(y)
