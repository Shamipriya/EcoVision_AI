
import tensorflow as tf

# Load your existing trained model
model = tf.keras.models.load_model("ecovision_model.keras")

# Load the same training and validation split
train_data = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=16
)

validation_data = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=16
)

# Find the pretrained MobileNetV2 model
base_model = next(
    layer for layer in model.layers
    if "mobilenetv2" in layer.name.lower()
)

# Unfreeze the last 20 layers
base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# Compile with a very small learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Save the best model during fine-tuning
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "ecovision_finetuned.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

# Stop early if validation loss stops improving
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Fine-tune for up to 10 epochs
model.fit(
    train_data,
    validation_data=validation_data,
    epochs=10,
    callbacks=[checkpoint, early_stop]
)

print("Fine-tuning completed!")
print("Best checkpoint saved as ecovision_finetuned.keras")
