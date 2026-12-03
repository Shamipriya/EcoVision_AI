
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# STEP 1: Page settings
st.set_page_config(
    page_title="EcoVision AI",
    page_icon="♻️",
    layout="centered"
)

# STEP 2: Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "ecovision_finetuned.keras"
    )

model = load_model()

# STEP 3: Load waste categories
with open("class_names.json", "r") as file:
    class_names = json.load(file)

# STEP 4: Website heading
st.title("♻️ EcoVision AI")

st.subheader(
    "Intelligent Waste Classification "
    "Using Computer Vision"
)

st.write(
    "Upload a waste image and let AI "
    "identify its category."
)

# STEP 5: Upload image
uploaded_file = st.file_uploader(
    "Choose a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Waste Image",
        use_container_width=True
    )

    # STEP 6: Preprocess image
    image = image.resize((224, 224))

    image_array = np.array(
        image, dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array, axis=0
    )

    # STEP 7: Predict category
    if st.button("Classify Waste"):

        prediction = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = np.argmax(
            prediction[0]
        )

        category = class_names[
            predicted_index
        ]

        confidence = float(
            prediction[0][predicted_index]
        )

        # STEP 8: Show prediction
        st.success(
            f"Predicted Waste: {category.upper()}"
        )

        st.write(
            f"Confidence: {confidence * 100:.2f}%"
        )

        st.progress(confidence)

        # STEP 9: Recycling guidance
        recycling_tips = {
            "cardboard": "Keep cardboard clean and dry before recycling.",
            "glass": "Check local glass recycling facilities.",
            "metal": "Collect metal separately for recycling.",
            "paper": "Recycle clean and dry paper.",
            "plastic": "Check the plastic type and local recycling rules.",
            "trash": "Check local waste disposal guidelines."
        }

        st.info(
            recycling_tips.get(
                category,
                "Dispose of waste responsibly."
            )
        )

st.divider()

st.caption(
    "EcoVision AI | Deep Learning Waste Classification"
)
