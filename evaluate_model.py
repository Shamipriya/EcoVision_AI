
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    accuracy_score
)
import json

# STEP 1: Load trained model
model = tf.keras.models.load_model(
    "ecovision_finetuned.keras"
)

# STEP 2: Load waste category names
with open("class_names.json", "r") as file:
    class_names = json.load(file)

# STEP 3: Load validation dataset
validation_data = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=32,
    shuffle=True
)

# STEP 4: Collect actual and predicted labels
actual = []
predicted = []

for images, labels in validation_data:

    probabilities = model.predict(
        images,
        verbose=0
    )

    actual.extend(labels.numpy())

    predicted.extend(
        np.argmax(probabilities, axis=1)
    )

# STEP 5: Calculate accuracy
accuracy = accuracy_score(actual, predicted)

print("\nEcoVision AI Model Evaluation")
print("--------------------------------")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

# STEP 6: Classification report
print("\nClassification Report:\n")

print(
    classification_report(
        actual,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )
)

# STEP 7: Generate confusion matrix
ConfusionMatrixDisplay.from_predictions(
    actual,
    predicted,
    labels=list(range(len(class_names))),
    display_labels=class_names,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("EcoVision AI - Confusion Matrix")
plt.tight_layout()

# STEP 8: Save confusion matrix
plt.savefig(
    "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)

# STEP 9: Display confusion matrix
plt.show()

print("\nModel Evaluation Completed Successfully!")
print("Confusion matrix saved as confusion_matrix.png")
