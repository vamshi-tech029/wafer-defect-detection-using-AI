# ================================
# 1. LOAD DATASET (WMM811K)
# ================================
import pickle
import numpy as np

with open('wm811k.pkl', 'rb') as f:
    data = pickle.load(f)

wafer_maps = np.array(data['waferMap'])
labels = np.array(data['failureType'])

print("Total samples:", len(wafer_maps))


# ================================
# 2. EXTRACT ONE IMAGE PER CLASS
# ================================
unique_classes = np.unique(labels)

selected_images = []
selected_labels = []

for cls in unique_classes:
    idx = np.where(labels == cls)[0][0]   # pick first occurrence
    selected_images.append(wafer_maps[idx])
    selected_labels.append(cls)

print("Classes found:", selected_labels)


# ================================
# 3. SAVE IMAGES
# ================================
import os
import cv2

os.makedirs("class_samples", exist_ok=True)

image_paths = []

for label, img in zip(selected_labels, selected_images):
    filename = f"class_samples/{label}.png"
    
    # Ensure proper format for saving
    img_to_save = (img * 255).astype(np.uint8) if img.max() <= 1 else img
    cv2.imwrite(filename, img_to_save)
    
    image_paths.append(filename)

print("Images saved successfully.")


# ================================
# 4. CREATE EXCEL (PATH VERSION)
# ================================
import pandas as pd

df = pd.DataFrame({
    "Class": selected_labels,
    "Image_Path": image_paths
})

df.to_excel("one_image_per_class.xlsx", index=False)

print("Excel with paths created.")


# ================================
# 5. CREATE EXCEL WITH IMAGES (BETTER FOR DEMO)
# ================================
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage

wb = Workbook()
ws = wb.active
ws.title = "Wafer Classes"

# Header
ws.cell(row=1, column=1).value = "Class"
ws.cell(row=1, column=2).value = "Image"

# Insert data + images
for i, (label, path) in enumerate(zip(selected_labels, image_paths), start=2):
    ws.cell(row=i, column=1).value = label
    
    img = XLImage(path)
    img.width = 120
    img.height = 120
    
    ws.add_image(img, f'B{i}')

wb.save("wafer_class_visual.xlsx")

print("Excel with embedded images created.")


# ================================
# 6. OPTIONAL: DISPLAY IN PYTHON (FOR CHECK)
# ================================
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

for i, (img, label) in enumerate(zip(selected_images, selected_labels)):
    plt.subplot(2, (len(selected_images)//2)+1, i+1)
    plt.imshow(img, cmap='gray')
    plt.title(label)
    plt.axis('off')

plt.tight_layout()
plt.show()