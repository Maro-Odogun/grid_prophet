import numpy as np # type: ignore
import pandas as pd
from datetime import timedelta, datetime
from data_loading import df

from data_preprocessing import cut_off_date, final_date, data


# Get every hour in the week immediately after the cutoff.
evaluation_start = cut_off_date + timedelta(days=1)
evaluation_end = final_date
evaluation_dates = pd.date_range(evaluation_start, evaluation_end, freq='D').repeat(24)


# Prepare the evaluation with aligned 0-23 hours and cyclical encoding
hours = np.tile(np.arange(0, 24), 7)


evaluation_week = pd.DataFrame({
    'Date': evaluation_dates,
    'Month': evaluation_dates.month,
    'Day': evaluation_dates.day_of_week,
    'Hour': hours,
    'Hour_sin': np.sin(2 * np.pi * hours / 24.0),
    'Hour_cos': np.cos(2 * np.pi * hours / 24.0),

})

# Calculate historical average temperature for each Month, Day, and Hour combination from the training portion
temp_mapping_eval = data.groupby(['Month', 'Day', 'Hour'])['temperature'].mean().reset_index()
temp_mapping_eval.rename(columns={'temperature': 'Proxy_Temperature'}, inplace=True)

# Map the proxy seasonal temperatures into our evaluation dataframe
evaluation_week = evaluation_week.merge(temp_mapping_eval, on=['Month', 'Day', 'Hour'], how='left')
# Fill any missing mappings with the overall historical average temperature
evaluation_week['Proxy_Temperature'] = evaluation_week['Proxy_Temperature'].fillna(data['temperature'].mean())


# Get every hour in the current week.
test_start = datetime.now().date()
test_end = test_start + timedelta(days=6)
test_dates = pd.date_range(test_start, test_end, freq='D').repeat(24)

test_week = pd.DataFrame({
    'Date': test_dates,
    'Month': test_dates.month,
    'Day': test_dates.day_of_week,
    'Hour': hours,
    'Hour_sin': np.sin(2 * np.pi * hours / 24.0),
    'Hour_cos': np.cos(2 * np.pi * hours / 24.0),
})

temp_mapping_test = df.groupby(['Month', 'Day', 'Hour'])['temperature'].mean().reset_index()
temp_mapping_test.rename(columns={'temperature': 'Proxy_Temperature'}, inplace=True)

test_week = test_week.merge(temp_mapping_test, on=['Month', 'Day', 'Hour'], how='left')
test_week['Proxy_Temperature'] = test_week['Proxy_Temperature'].fillna(df['temperature'].mean())


# print(evaluation_week.head())
# print(test_week.head())