import tensorflow as tf
from tensorflow.keras import layers, models
import keras_tuner as kt

# Load dataset from subfolders.

data_dir = "data/epl-logos-big/"

# Set batch size and image resolution.
batch_size = 32
img_size = (64, 64)

# Load train and validation datasets.
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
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

# Check how many classes (subfolders) were found.
class_names = train_ds.class_names
print("Classes found:", class_names)

# Cache and prefetch datasets.
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


# Define model-building function.

def build_model(hp):
    model = models.Sequential()

    # First Conv layer
    filters1 = hp.Choice('filters1', values=[16, 32, 64], default=32)
    model.add(layers.Conv2D(filters1, (3, 3), activation='relu', input_shape=(img_size[0], img_size[1], 3)))
    model.add(layers.MaxPooling2D((2, 2)))

    # Second conv layer
    filters2 = hp.Choice('filters2', values=[32, 64, 128], default=64)
    model.add(layers.Conv2D(filters2, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    # Third conv layer
    filters3 = hp.Choice('filters3', values=[64, 128, 256], default=128)
    model.add(layers.Conv2D(filters3, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))

    # Flatten and apply dropout
    model.add(layers.Flatten())
    dropout_rate = hp.Float('dropout_rate', min_value=0.0, max_value=0.5, step=0.1, default=0.5)
    model.add(layers.Dropout(dropout_rate))

    # Dense layer
    dense_units = hp.Choice('dense_units', values=[128, 256, 512], default=256)
    model.add(layers.Dense(dense_units, activation='relu'))

    # Output layer: units = number of classes
    model.add(layers.Dense(len(class_names), activation='softmax'))

    # Choose learning rate
    learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4], default=1e-3)
    model.compile(
        optimiser=tf.keras.optimisers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# Tuner set up

tuner = kt.RandomSearch(
    build_model,
    objective='val_accuracy',
    max_trials=5,
    executions_per_trial=1,
    directory='my_tuner_results',
    project_name='epl_cnn_tuning'
)

tuner.search_space_summary()

# Run hyper-parameter search.

# Use a smaller number of epochs for each trial to save time.
tuning_epochs = 5
tuner.search(
    train_ds,
    validation_data=val_ds,
    epochs=tuning_epochs
)

# Get the best hyperparameters.
best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
print("Best hyperparameters found:", best_hp.values)

# Build and train best model.

best_model = tuner.hypermodel.build(best_hp)
best_model.summary()

# Train best model further.
final_epochs = 10
history = best_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=final_epochs
)

# Evaluate and save tuned model.

loss, acc = best_model.evaluate(val_ds)
print(f"Validation accuracy (tuned): {acc:.2f}")

best_model.save("models/epl_logos_cnn_tuned.h5")
print("Tuned model saved to models/epl_logos_cnn_tuned.h5")