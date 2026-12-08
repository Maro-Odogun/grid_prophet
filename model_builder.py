import numpy as np  # type: ignore
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import InputLayer, Dense, LSTM
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from data_preprocessing import feature_columns, WINDOW_SIZE

model = Sequential()
model.add(InputLayer((WINDOW_SIZE, len(feature_columns) + 1)))
model.add(LSTM(128))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='linear'))
model.compile(optimizer=Adam(learning_rate=0.0001), loss='mean_squared_error')


# Configure early stopping with a patience of 4 epochs
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=4,
    restore_best_weights=True,
    verbose=1
)

# Configure model checkpointing to save the best model weights
model_checkpoint = ModelCheckpoint(
    filepath='model/gridprophet.keras',
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

callbacks = [early_stopping, model_checkpoint]

# print("Done")


