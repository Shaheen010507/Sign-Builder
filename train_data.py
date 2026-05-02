import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

DATA_DIR = "data"

X = []
y = []

labels = sorted(os.listdir(DATA_DIR))

for idx, label in enumerate(labels):

    folder = os.path.join(DATA_DIR, label)

    for file in os.listdir(folder):

        data = np.load(os.path.join(folder, file))

        X.append(data)
        y.append(idx)

X = np.array(X)
y = to_categorical(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

model = Sequential([
    Dense(256, activation='relu', input_shape=(63,)),
    Dropout(0.3),

    Dense(128, activation='relu'),
    Dropout(0.3),

    Dense(64, activation='relu'),

    Dense(len(labels), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32
)

model.save("models/sign_model.h5")

print("Model saved successfully.")