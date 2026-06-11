import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from scikeras.wrappers import KerasRegressor
import yfinance as yf
import os
import pickle

np.random.seed(42)
tf.random.set_seed(42)

print("Downloading Tesla stock data from Yahoo Finance...")
df = yf.download("TSLA", start="2010-01-01", progress=True)
df.to_csv("TSLA.csv")
print(f"Shape: {df.shape}")

df.ffill(inplace=True)
df.dropna(inplace=True)

data = df[['Close']].copy()
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

LOOK_BACK = 60
def create_sequences(data, look_back):
    X, y = [], []
    for i in range(look_back, len(data)):
        X.append(data[i-look_back:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, LOOK_BACK)
X = X.reshape(X.shape[0], X.shape[1], 1)
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

def build_simple_rnn():
    model = Sequential([
        SimpleRNN(50, return_sequences=False, input_shape=(LOOK_BACK, 1)),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

simple_rnn = build_simple_rnn()
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
checkpoint = ModelCheckpoint('simple_rnn_best.h5', save_best_only=True, monitor='val_loss')
print("Training SimpleRNN...")
simple_rnn.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1,
               callbacks=[early_stop, checkpoint], verbose=1)
simple_rnn.save('simple_rnn_model.h5')

def build_lstm(units=50, dropout_rate=0.2, learning_rate=0.001):
    model = Sequential([
        LSTM(units, return_sequences=False, input_shape=(LOOK_BACK, 1)),
        Dropout(dropout_rate),
        Dense(25, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse', metrics=['mae'])
    return model

lstm_regressor = KerasRegressor(model=build_lstm, verbose=0, epochs=30, batch_size=32)
param_grid = {
    'model__units': [50, 100],
    'model__dropout_rate': [0.2, 0.3],
    'model__learning_rate': [0.001, 0.01]
}
tscv = TimeSeriesSplit(n_splits=2)
print("Starting GridSearchCV for LSTM...")
grid_search = GridSearchCV(estimator=lstm_regressor, param_grid=param_grid, cv=tscv,
                           scoring='neg_mean_squared_error', n_jobs=1, verbose=1)
grid_search.fit(X_train, y_train)
print("Best params:", grid_search.best_params_)

best_lstm = build_lstm(units=grid_search.best_params_['model__units'],
                       dropout_rate=grid_search.best_params_['model__dropout_rate'],
                       learning_rate=grid_search.best_params_['model__learning_rate'])
print("Training best LSTM...")
best_lstm.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1,
              callbacks=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)],
              verbose=1)
best_lstm.save('lstm_model.h5')

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("All models saved successfully!")
