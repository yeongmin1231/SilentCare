"""
lstm_numpy.py
Keras로 학습한 모델 (LSTM(64) -> Dense(32, relu) -> Dense(1, sigmoid))을 NumPy만으로 계산합니다.
PC에 TensorFlow를 설치하지 않고 실시간 추론을 하기 위한 용도입니다.
가중치 파일(lstm_weights.npz)은 export_lstm_numpy.py가 만듭니다.
"""

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyLSTM:
    def __init__(self, path):
        w = np.load(path)
        self.Wk = w["lstm_kernel"].astype(np.float32)           # (66, 4*units)  게이트 순서: i, f, c, o
        self.Wr = w["lstm_recurrent"].astype(np.float32)        # (units, 4*units)
        self.b = w["lstm_bias"].astype(np.float32)              # (4*units,)
        self.W1 = w["dense1_kernel"].astype(np.float32)
        self.b1 = w["dense1_bias"].astype(np.float32)
        self.W2 = w["dense2_kernel"].astype(np.float32)
        self.b2 = w["dense2_bias"].astype(np.float32)
        self.units = self.Wr.shape[0]

    def predict(self, X):
        """X: (30, 66) 또는 (N, 30, 66) -> 낙상 확률 (float 또는 길이 N 배열)"""
        X = np.asarray(X, dtype=np.float32)
        single = X.ndim == 2
        if single:
            X = X[None]
        n, steps, _ = X.shape
        h = np.zeros((n, self.units), dtype=np.float32)
        c = np.zeros((n, self.units), dtype=np.float32)
        zx = X @ self.Wk + self.b                               # (n, steps, 4*units)
        for t in range(steps):
            z = zx[:, t] + h @ self.Wr
            i, f, g, o = np.split(z, 4, axis=1)
            i, f, o = _sigmoid(i), _sigmoid(f), _sigmoid(o)
            g = np.tanh(g)
            c = f * c + i * g
            h = o * np.tanh(c)
        d = np.maximum(h @ self.W1 + self.b1, 0.0)
        p = _sigmoid(d @ self.W2 + self.b2).ravel()
        return float(p[0]) if single else p
