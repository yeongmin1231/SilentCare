from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, RepeatVector
from tensorflow.keras.layers import TimeDistributed, Dense

autoencoder = Sequential([
    LSTM(64, activation='relu',
         input_shape=(30, 66),
         return_sequences=False),

    RepeatVector(30),

    LSTM(64, activation='relu',
         return_sequences=True),

    TimeDistributed(Dense(66))
])

autoencoder.compile(
    optimizer='adam',
    loss='mse'
)

autoencoder.fit(X, X,
                epochs=10,
                batch_size=16)