
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
import json

# STEP 1: Dataset settings
dataset_path = "dataset"
image_size = (224, 224)
batch_size = 32

# STEP 2: Load training dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=image_size,
    batch_size=batch_size
)

# STEP 3: Load validation dataset
validation_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=image_size,
    batch_size=batch_size
)

# STEP 4: Get category names
class_names = train_data.class_names

print("Waste Categories:", class_names)
print("Total Categories:", len(class_names))

# Save class names
with open("class_names.json", "w") as file:
    json.dump(class_names, file)

# STEP 5: Improve dataset loading speed
AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(AUTOTUNE)
validation_data = validation_data.prefetch(AUTOTUNE)

# STEP 6: Load MobileNetV2
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# STEP 7: Build AI model
inputs = layers.Input(shape=(224, 224, 3))

# Image augmentation
x = layers.RandomFlip("horizontal")(inputs)
x = layers.RandomRotation(0.1)(x)

# MobileNetV2 preprocessing
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

# Feature extraction
x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)

# Classification layer
outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = Model(inputs, outputs)

# STEP 8: Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display model architecture
model.summary()

# STEP 9: Train model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=10
)

# STEP 10: Evaluate model
loss, accuracy = model.evaluate(validation_data)

print("Validation Accuracy:", accuracy * 100, "%")
print("Validation Loss:", loss)

# STEP 11: Save trained model
model.save("ecovision_model.keras")

print("EcoVision AI Model Trained Successfully!")
