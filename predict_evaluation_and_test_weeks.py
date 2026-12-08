from pathlib import Path

import numpy as np # type: ignore
import pandas as pd
from data_loading import df
from data_preprocessing import feature_scaler, target_scaler, feature_columns, target_column, WINDOW_SIZE
from evaluation_and_test_weeks import evaluation_week, test_week, evaluation_start, evaluation_end
from tensorflow.keras.models import load_model


model = load_model("model/gridprophet.keras")


# 1. Create a copy of the dataframe to substitute proxy temperatures for the prediction week
df_predict = df.copy()
# Generate cyclical transformations for hours in df_predict to match our feature set
df_predict['Hour_sin'] = np.sin(2 * np.pi * df_predict['Hour'] / 24.0)
df_predict['Hour_cos'] = np.cos(2 * np.pi * df_predict['Hour'] / 24.0)

# 2. Corrected logical combination with parentheses and bitwise & operator
evaluation_mask = (df_predict.index >= evaluation_start) & (df_predict.index <= evaluation_end)

# 3. Align indices and map the proxy temperatures onto the prediction week
mapped_temps = df_predict.loc[evaluation_mask].reset_index().merge(
    evaluation_week[['Month', 'Day', 'Hour', 'Proxy_Temperature']],
    on=['Month', 'Day', 'Hour'],
    how='left'
)['Proxy_Temperature'].values

df_predict.loc[evaluation_mask, 'temperature'] = mapped_temps

# 4. Scale the adjusted features using the existing fitted feature_scaler
full_scaled_features = feature_scaler.transform(df_predict[feature_columns])
full_scaled_target = target_scaler.transform(df_predict[[target_column]])
df_scaled_all = pd.DataFrame(
    np.column_stack([full_scaled_features, full_scaled_target]),
    columns=feature_columns + [target_column],
    index=df_predict.index
)

# 5. Predict the evaluation week recursively using previous predictions as targets
evaluation_predictions_scaled = []
startIndex = len(df_scaled_all) - 168

for i in range(168):
    window = df_scaled_all.iloc[startIndex - WINDOW_SIZE + i : startIndex + i].to_numpy()
    model_input = window.reshape(1, WINDOW_SIZE, len(feature_columns) + 1)
    pred = model.predict(model_input, verbose=0)[0, 0]
    df_scaled_all.iloc[startIndex + i, -1] = pred
    evaluation_predictions_scaled.append(pred)

# 6. Inverse transform the predictions back to the original scale
evaluation_week['Toronto_Predicted'] = target_scaler.inverse_transform(
    np.array(evaluation_predictions_scaled).reshape(-1, 1)
).flatten()

evaluation_actuals = (
    df.loc[evaluation_mask, ['Hour', 'Toronto']]
    .reset_index()
    .rename(columns={'Toronto': 'Toronto_Actual'})
)
evaluation_week = evaluation_week.merge(
    evaluation_actuals,
    on=['Date', 'Hour'],
    how='left',
    validate='one_to_one',
)

# 1. Rename Proxy_Temperature to temperature to align with feature columns
test_week_aligned = test_week.copy()
test_week_aligned['temperature'] = test_week_aligned['Proxy_Temperature']
# Provide a placeholder for Toronto column since it's required in df and for target scaling shape
test_week_aligned['Toronto'] = 0.0

# 2. Append test week to df to easily scale and retrieve the 168-hour window context
df_predict_test = df.copy()
# Keep only matching columns for concat
keep_cols = ['Year', 'Month', 'Day', 'Hour', 'Hour_sin', 'Hour_cos', 'temperature', 'Toronto']
test_week_aligned['Year'] = test_week_aligned['Date'].dt.year
test_week_aligned = test_week_aligned.set_index('Date')[keep_cols]

# Combine df and test_week
combined_df = pd.concat([df_predict_test[keep_cols], test_week_aligned], axis=0)

# 3. Scale features using previously fitted scalers
scaled_features_test = feature_scaler.transform(combined_df[feature_columns])
scaled_target_test = target_scaler.transform(combined_df[[target_column]])

combined_scaled = pd.DataFrame(
    np.column_stack([scaled_features_test, scaled_target_test]),
    columns=feature_columns + [target_column],
    index=combined_df.index
)

# 4. Predict the test week recursively using previous predictions as targets
test_predictions_scaled = []
# The test week predictions start exactly after our historical df ends
startIndex = len(df)

for i in range(168):
    # Grab the previous 168 hours of data relative to the current step i
    window = combined_scaled.iloc[startIndex - WINDOW_SIZE + i : startIndex + i].to_numpy()
    model_input = window.reshape(1, WINDOW_SIZE, len(feature_columns) + 1)
    pred = model.predict(model_input, verbose=0)[0, 0]
    # Feed this scaled prediction into the next hourly input window.
    combined_scaled.iloc[startIndex + i, -1] = pred
    test_predictions_scaled.append(pred)

# 5. Inverse-transform the predictions back to the original scale and save them
test_week['Toronto_Predicted'] = target_scaler.inverse_transform(
    np.array(test_predictions_scaled).reshape(-1, 1)
).flatten()

prediction_dir = Path(__file__).resolve().parent / 'predictions'
prediction_dir.mkdir(parents=True, exist_ok=True)
evaluation_week.to_csv(prediction_dir / 'evaluation_week.csv', index=False)
test_week.to_csv(prediction_dir / 'test_week.csv', index=False)

