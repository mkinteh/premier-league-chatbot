import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Path to dataset (each subfolder is a class).
data_dir = "data/epl-logos-big/"

# Set batch size and image resolution.
batch_size = 32
img_size = (64, 64)

# Load train and validation datasets.
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,  # Use 80% of images for training, 20% for validation
    subset="training",
    seed=123,  # Seed for reproducibility
    image_size=img_size,
    batch_size=batch_size
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

# Display discovered classes.
class_names = train_ds.class_names
print("Classes found:", class_names)

# Cache and prefetch datasets.
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Build CNN model.

model = models.Sequential([
    # 2D convolution layer
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_size[0], img_size[1], 3)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    # Output layer: units = number of classes
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(optimiser='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Train the model.

# Adjust epochs as needed
epochs = 10
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

# Evaluate and save the model.

loss, acc = model.evaluate(val_ds)
print(f"Validation accuracy: {acc:.2f}")

# Save the model.
model.save("models/epl_logos_cnn.h5")
print("Model saved to models/epl_logos_cnn.h5")