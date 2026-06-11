# %% [markdown]
# # Tesla Stock Price Prediction
# ## Using SimpleRNN and LSTM with Hyperparameter Tuning

# %% [markdown]
# ### 1. Setup and Data Loading

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from scikeras.wrappers import KerasRegressor

import gdown
import os

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# %% [markdown]
# #### Download dataset from Google Drive (if not already present)

# %%
file_id = "1BHzdUi6-iKz7a3tnZunxcp_Td-7124C7"
url = f"https://drive.google.com/uc?id={file_id}"
data_path = "TSLA.csv"

if not os.path.exists(data_path):
    print("Downloading dataset...")
    gdown.download(url, data_path, quiet=False)
else:
    print("Dataset already exists.")

# %%
# Load the data
df = pd.read_csv(data_path, parse_dates=['Date'], index_col='Date')
print(f"Shape: {df.shape}")
df.head()

# %% [markdown]
# ### 2. Data Cleaning & Missing Value Handling

# %%
# Check for missing values
print("Missing values per column:")
print(df.isnull().sum())

# Visualize missing values
plt.figure(figsize=(12,4))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
plt.title("Missing Values Heatmap")
plt.show()

# %%
# For time series data, forward fill is most appropriate (no future leakage)
df.ffill(inplace=True)

# Check again
print(f"Remaining missing values: {df.isnull().sum().sum()}")

# Drop any remaining rows with NaN (should be none)
df.dropna(inplace=True)

# %% [markdown]
# ### 3. Exploratory Data Analysis (EDA)

# %%
# Plot closing price over time
plt.figure(figsize=(14,6))
plt.plot(df.index, df['Close'], label='Close Price', color='blue')
plt.title('Tesla Stock Closing Price History')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True)
plt.show()

# %%
# Distribution of closing price
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
sns.histplot(df['Close'], kde=True, bins=50, color='green')
plt.title('Distribution of Closing Price')

plt.subplot(1,2,2)
sns.boxplot(y=df['Close'], color='orange')
plt.title('Boxplot of Closing Price')
plt.tight_layout()
plt.show()

# %%
# Volume over time
plt.figure(figsize=(14,4))
plt.plot(df.index, df['Volume'], color='purple', alpha=0.7)
plt.title('Trading Volume Over Time')
plt.xlabel('Date')
plt.ylabel('Volume')
plt.grid(True)
plt.show()

# %%
# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df[['Open','High','Low','Close','Adj Close','Volume']].corr(), 
            annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Matrix')
plt.show()

# %% [markdown]
# ### 4. Feature Engineering & Data Preprocessing
# We will use only the **'Close'** price as the target.

# %%
# Use only closing price
data = df[['Close']].copy()

# Normalize the data
scaler = MinMaxScaler(feature_range=(0,1))
scaled_data = scaler.fit_transform(data)

# %%
# Function to create sequences for supervised learning
def create_sequences(data, look_back=60):
    X, y = [], []
    for i in range(look_back, len(data)):
        X.append(data[i-look_back:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

LOOK_BACK = 60  # use past 60 days to predict next day

X, y = create_sequences(scaled_data, LOOK_BACK)

print(f"X shape: {X.shape}")   # (samples, timesteps)
print(f"y shape: {y.shape}")

# Reshape X to (samples, timesteps, features) for RNN/LSTM
X = X.reshape(X.shape[0], X.shape[1], 1)
print(f"Reshaped X: {X.shape}")

# %%
# Train-test split (chronological order)
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# %% [markdown]
# ### 5. SimpleRNN Model

# %%
# Build SimpleRNN model
def build_simple_rnn():
    model = Sequential([
        SimpleRNN(50, return_sequences=False, input_shape=(LOOK_BACK, 1)),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

simple_rnn_model = build_simple_rnn()
simple_rnn_model.summary()

# %%
# Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
checkpoint = ModelCheckpoint('simple_rnn_best.h5', save_best_only=True, monitor='val_loss')

# Train
history_simple = simple_rnn_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# %%
# Plot training history
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history_simple.history['loss'], label='Train Loss')
plt.plot(history_simple.history['val_loss'], label='Val Loss')
plt.title('SimpleRNN Loss')
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history_simple.history['mae'], label='Train MAE')
plt.plot(history_simple.history['val_mae'], label='Val MAE')
plt.title('SimpleRNN MAE')
plt.xlabel('Epochs')
plt.ylabel('MAE')
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 6. LSTM Model with Hyperparameter Tuning (GridSearchCV)

# %%
# Function to build LSTM model for GridSearchCV
def build_lstm(units=50, dropout_rate=0.2, learning_rate=0.001):
    model = Sequential([
        LSTM(units, return_sequences=False, input_shape=(LOOK_BACK, 1)),
        Dropout(dropout_rate),
        Dense(25, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse', metrics=['mae'])
    return model

# Wrap for scikit-learn
lstm_regressor = KerasRegressor(model=build_lstm, verbose=0, epochs=30, batch_size=32)

# Parameter grid
param_grid = {
    'model__units': [50, 100],
    'model__dropout_rate': [0.2, 0.3],
    'model__learning_rate': [0.001, 0.01]
}

# TimeSeriesSplit for time series cross-validation
tscv = TimeSeriesSplit(n_splits=3)

grid_search = GridSearchCV(estimator=lstm_regressor, param_grid=param_grid, 
                           cv=tscv, scoring='neg_mean_squared_error', n_jobs=1, verbose=1)

# %%
# Note: This may take a few minutes. For demonstration we use fewer epochs (30)
grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best CV MSE:", -grid_search.best_score_)

# %%
# Build the best LSTM model
best_lstm = build_lstm(units=grid_search.best_params_['model__units'],
                       dropout_rate=grid_search.best_params_['model__dropout_rate'],
                       learning_rate=grid_search.best_params_['model__learning_rate'])

# Train with early stopping
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
checkpoint = ModelCheckpoint('lstm_best.h5', save_best_only=True, monitor='val_loss')

history_lstm = best_lstm.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# %%
# Plot LSTM training history
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history_lstm.history['loss'], label='Train Loss')
plt.plot(history_lstm.history['val_loss'], label='Val Loss')
plt.title('LSTM Loss')
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history_lstm.history['mae'], label='Train MAE')
plt.plot(history_lstm.history['val_mae'], label='Val MAE')
plt.title('LSTM MAE')
plt.xlabel('Epochs')
plt.ylabel('MAE')
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 7. Model Evaluation – 1‑Day, 5‑Day, 10‑Day Predictions

# %%
# Helper: recursive multi-step forecast
def predict_future(model, last_sequence, n_steps, scaler):
    """
    Predict next n_steps days recursively.
    last_sequence: shape (look_back, 1) scaled
    """
    current_seq = last_sequence.copy()
    predictions = []
    for _ in range(n_steps):
        next_pred = model.predict(current_seq.reshape(1, LOOK_BACK, 1), verbose=0)[0,0]
        predictions.append(next_pred)
        # Update sequence: drop first value and append prediction
        current_seq = np.append(current_seq[1:], next_pred)
    # Inverse transform
    predictions = np.array(predictions).reshape(-1,1)
    return scaler.inverse_transform(predictions).flatten()

# %%
# Get the last sequence from the test set (before first test point)
last_train_seq = scaled_data[train_size - LOOK_BACK : train_size].reshape(-1)

# Evaluate for SimpleRNN
simple_rnn_pred_1d = best_lstm.predict(X_test, verbose=0).flatten()  # using LSTM for comparison; re-evaluate SimpleRNN?
# Re‑evaluate SimpleRNN properly:
simple_rnn_pred_1d = simple_rnn_model.predict(X_test, verbose=0).flatten()
simple_rnn_pred_5d = predict_future(simple_rnn_model, last_train_seq, 5, scaler)
simple_rnn_pred_10d = predict_future(simple_rnn_model, last_train_seq, 10, scaler)

# For LSTM
lstm_pred_1d = best_lstm.predict(X_test, verbose=0).flatten()
lstm_pred_5d = predict_future(best_lstm, last_train_seq, 5, scaler)
lstm_pred_10d = predict_future(best_lstm, last_train_seq, 10, scaler)

# Actual values (inverse transform)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()

# %%
# Define metric function
def compute_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae}

# For 1‑day predictions (test set)
simple_rnn_metrics_1d = compute_metrics(y_test_actual, scaler.inverse_transform(simple_rnn_pred_1d.reshape(-1,1)).flatten())
lstm_metrics_1d = compute_metrics(y_test_actual, scaler.inverse_transform(lstm_pred_1d.reshape(-1,1)).flatten())

# For 5‑day and 10‑day we need actual future values from test set
actual_next_5 = y_test_actual[:5]
actual_next_10 = y_test_actual[:10]

simple_rnn_metrics_5d = compute_metrics(actual_next_5, simple_rnn_pred_5d[:5])
simple_rnn_metrics_10d = compute_metrics(actual_next_10, simple_rnn_pred_10d[:10])

lstm_metrics_5d = compute_metrics(actual_next_5, lstm_pred_5d[:5])
lstm_metrics_10d = compute_metrics(actual_next_10, lstm_pred_10d[:10])

# %%
# Display comparison table
comparison = pd.DataFrame({
    'Model': ['SimpleRNN', 'LSTM'],
    '1-Day MSE': [simple_rnn_metrics_1d['MSE'], lstm_metrics_1d['MSE']],
    '1-Day RMSE': [simple_rnn_metrics_1d['RMSE'], lstm_metrics_1d['RMSE']],
    '5-Day MSE': [simple_rnn_metrics_5d['MSE'], lstm_metrics_5d['MSE']],
    '5-Day RMSE': [simple_rnn_metrics_5d['RMSE'], lstm_metrics_5d['RMSE']],
    '10-Day MSE': [simple_rnn_metrics_10d['MSE'], lstm_metrics_10d['MSE']],
    '10-Day RMSE': [simple_rnn_metrics_10d['RMSE'], lstm_metrics_10d['RMSE']]
})
print(comparison)

# %%
# Visualization: Actual vs Predicted (1-day)
plt.figure(figsize=(14,6))
plt.plot(y_test_actual, label='Actual Close Price', color='black')
plt.plot(scaler.inverse_transform(simple_rnn_pred_1d.reshape(-1,1)), label='SimpleRNN Predictions', alpha=0.7)
plt.plot(scaler.inverse_transform(lstm_pred_1d.reshape(-1,1)), label='LSTM Predictions', alpha=0.7)
plt.title('1-Day Ahead Predictions on Test Set')
plt.xlabel('Test Sample Index')
plt.ylabel('Price (USD)')
plt.legend()
plt.grid(True)
plt.show()

# %% [markdown]
# ### 8. Save Models and Scaler for Streamlit Deployment

# %%
# Save models
simple_rnn_model.save('simple_rnn_model.h5')
best_lstm.save('lstm_model.h5')

# Save scaler
import pickle
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Models and scaler saved successfully.")