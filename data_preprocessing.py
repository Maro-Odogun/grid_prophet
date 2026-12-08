from datetime import timedelta, datetime
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np # type: ignore

from data_loading import df


# The cutoff is one week before the final date in the data.
final_date = df.index.max()
cut_off_date = final_date - timedelta(days=7)

# Only rows on or before the cutoff may be used for training.
data = df[df.index <= cut_off_date].copy()
# print(f'Training ends at {cut_off_date.date()} with {len(data)} hourly rows')

feature_columns = ['Month', 'Day', 'Hour', 'Hour_sin', 'Hour_cos', 'temperature']
target_column = 'Toronto'
WINDOW_SIZE = 168

# Fit scalers only on the training portion to avoid future information leakage.
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()
feature_scaler.fit(data.iloc[:][feature_columns])
target_scaler.fit(data.iloc[:][[target_column]])

scaled_features = feature_scaler.transform(data[feature_columns])
scaled_target = target_scaler.transform(data[[target_column]])
data_scaled = pd.DataFrame(
    np.column_stack([scaled_features, scaled_target]),
    columns=feature_columns + [target_column],
)

# print(data_scaled.iloc[15:20])

# Generate the Input Output Pairs
def df_to_X_y(df, window_size=168):
    df_as_np = df.to_numpy()
    X = []
    y = []
    for i in range(len(df) - window_size):
        X.append(df_as_np[i:i+window_size])
        y.append(df_as_np[i+window_size, -1])

    return np.array(X), np.array(y)

X1, y1 = df_to_X_y(data_scaled, WINDOW_SIZE)

