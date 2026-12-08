import numpy as np # type: ignore
from data_preprocessing import X1, y1, data
from model_builder import model, callbacks

print(data[['Toronto', 'temperature']].isna().sum())
print(np.isfinite(X1).all(), np.isfinite(y1).all())

split_index = int(len(X1) * 0.8)
X_train = X1[:split_index]
y_train = y1[:split_index]
X_val = X1[split_index:]
y_val = y1[split_index:]

# Train the model with early stopping and model checkpointing callbacks enabled
model.fit(
    X_train,
    y_train,
    epochs=50,
    verbose=1,
    validation_data=(X_val, y_val),
    callbacks=callbacks
)