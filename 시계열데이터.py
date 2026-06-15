import pandas as pd
import numpy as np

data = pd.read_csv('pose_data.csv', header=None)

sequence_length = 30

sequences = []

for i in range(len(data) - sequence_length):
    seq = data.iloc[i:i+sequence_length].values
    sequences.append(seq)

X = np.array(sequences)

print(X.shape)
X_pred = autoencoder.predict(X)

mse = np.mean(
    np.power(X - X_pred, 2),
    axis=(1,2)
)

threshold = np.mean(mse) + 2*np.std(mse)

anomaly = mse > threshold

print(anomaly[:10])