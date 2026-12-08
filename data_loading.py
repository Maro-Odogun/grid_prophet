import pandas as pd
import numpy as np # type: ignore

# Get Temp Data and Format it accordingly
df_weather = pd.read_csv('data/weatherstats_toronto_hourly.csv')

s = df_weather['date_time_local'].str.strip()
local = pd.to_datetime(s.str[:-4])              # drops " EST"/" EDT"
offset_h = s.str[-3:].map({'EST': -5, 'EDT': -4})

# Convert everything to fixed EST (UTC-5), no daylight saving
df_weather['ts_est'] = local + pd.to_timedelta(-5 - offset_h, unit='h')

# Get local hour (0 to 23) and local date directly from the local timestamp
df_weather['Date'] = local.dt.normalize() # type: ignore
df_weather['Hour'] = local.dt.hour # type: ignore

# Filter out every date before 2024
df_weather = df_weather[df_weather['Date'] >= '2024-01-01']


# Load Power Demand Data from 2024 - Present
df_2024 = pd.read_csv('data/PUB_DemandZonal_2024.csv', parse_dates=['Date'])
df_2025 = pd.read_csv('data/PUB_DemandZonal_2025.csv', parse_dates=['Date'])
df_2026 = pd.read_csv('data/PUB_DemandZonal_2026.csv', parse_dates=['Date'])
df = pd.concat([df_2024, df_2025, df_2026], axis=0)

df = df[['Date', 'Hour', 'Toronto']]
df = df.sort_values(['Date', 'Hour']).set_index('Date') # type: ignore
df['Year'] = df.index.year
df['Month'] = df.index.month
df['Hour'] = df['Hour'] - 1
df['Day'] = df.index.day_of_week 
df = df[['Year', 'Month', 'Day', 'Hour', 'Toronto']]

# Reset the index of df to access 'Date' as a column for merging
df = df.reset_index()

### PREPARE 
# Ensure types match before merging
df['Date'] = pd.to_datetime(df['Date'])
df_weather['Date'] = pd.to_datetime(df_weather['Date'])
df['Hour'] = df['Hour'].astype(int)
df_weather['Hour'] = df_weather['Hour'].astype(int)

# Merge temperature from df_weather
df = df.merge(df_weather[['Date', 'Hour', 'temperature']], on=['Date', 'Hour'], how='left')

# Restore 'Date' as the index
df = df.set_index('Date')

# Handle missing temperature values
df['temperature'] = df['temperature'].interpolate()
df['temperature'] = df['temperature'].bfill().ffill()

# Encode the 'Hour' column using sine and cosine transformations to capture circularity
df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24.0)
df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24.0)

# Display the merged dataframe
# print(df.head())


