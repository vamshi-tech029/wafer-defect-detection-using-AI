import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import random

from src.model import get_model
from src.data_loader import load_wafer_data, encode_labels, filter_valid_data

# Load data
wafer_maps, labels = load_wafer_data("data/raw/WM811K.pkl")
labels, label_encoder = encode_labels(labels)
wafer_maps, labels = filter_valid_data(wafer_maps, labels)

# Remove class 8
filtered_maps = []
filtered_labels = []

for wm, lbl in zip(wafer_maps, labels):
    if lbl != 8:
        filtered_maps.append(wm)
        filtered_labels.append(lbl)

wafer_maps = filtered_maps
labels = np.array(filtered_labels)

# Load model
model = get_model(num_classes=8)
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

class_names = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Random", "Scratch", "Near-full"
]

correct = 0
num_samples = 20

# 🔥 CORRECT LOOP
for i in range(num_samples):

    idx = random.randint(0, len(wafer_maps) - 1)

    sample = wafer_maps[idx]
    actual = labels[idx]

    # Save image
    filename = f"sample_{i}.png"
    plt.imshow(sample, cmap='gray')
    plt.title(class_names[actual])
    plt.savefig(filename)
    plt.close()

    # Preprocess
    img = cv2.resize(sample, (64, 64)).astype('float32')
    img = img / 2.0
    img = torch.tensor(img).unsqueeze(0).unsqueeze(0)

    # Predict
    with torch.no_grad():
        output = model(img)
        pred = torch.argmax(output, dim=1).item()

    print(f"\nSample {i+1}")
    print("Saved as:", filename)
    print("Predicted:", pred, "-", class_names[pred])
    print("Actual   :", actual, "-", class_names[actual])

    if pred == actual:
        correct += 1

print(f"\nAccuracy on {num_samples} samples: {correct}/{num_samples}")