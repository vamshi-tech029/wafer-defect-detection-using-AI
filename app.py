import streamlit as st
import torch
import numpy as np
import json
from PIL import Image

from src.model import get_model
from src.dataset import WaferDataset


# =====================
# LOAD MODEL + MAPPING
# =====================
@st.cache_resource
def load_all():
    model = get_model(num_classes=8)
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    model.eval()

    with open("class_mapping.json") as f:
        mapping = json.load(f)

    # reverse mapping: new_label -> original_label
    reverse_mapping = {int(v): int(k) for k, v in mapping.items()}

    return model, reverse_mapping


model, reverse_mapping = load_all()

# original class names (fixed order)
class_names = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Random", "Scratch", "Near-full"
]


# =====================
# UI
# =====================
st.title("Wafer Defect Classifier")

uploaded_file = st.file_uploader(
    "Upload Wafer Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # =====================
    # LOAD IMAGE
    # =====================
    image = Image.open(uploaded_file).convert("L")
    img = np.array(image).astype(np.float32)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    # =====================
    # PREPROCESS (CRITICAL FIX)
    # =====================
    # Use SAME dataset pipeline as training
    dataset = WaferDataset([img], [0], augment=False)
    img_tensor, _ = dataset[0]

    # add batch dimension
    img_tensor = img_tensor.unsqueeze(0)

    # =====================
    # DEBUG (DON'T REMOVE)
    # =====================
    st.write("DEBUG range:", img_tensor.min().item(), img_tensor.max().item())
    st.write("DEBUG shape:", tuple(img_tensor.shape))

    # expected:
    # range ~ 0 to 1
    # shape = (1, 2, 128, 128)

    # =====================
    # PREDICTION
    # =====================
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    # decode label
    original_label = reverse_mapping[pred]
    prediction_name = class_names[original_label]
    confidence = probs[0][pred].item() * 100

    # =====================
    # OUTPUT
    # =====================
    st.subheader(f"Prediction: {prediction_name}")
    st.write(f"Confidence: {confidence:.2f}%")

    # =====================
    # FULL PROBABILITIES
    # =====================
    st.subheader("Class Probabilities")

    for i, p in enumerate(probs[0]):
        original_i = reverse_mapping[i]
        st.write(f"{class_names[original_i]}: {p.item()*100:.2f}%")