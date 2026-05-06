import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load dataset
def load_wafer_data(path):
    df = pd.read_pickle(path)

    # Keep only rows with valid labels
    df = df[df['failureType'].apply(lambda x: len(x) > 0)]

    wafer_maps = df['waferMap'].values
    raw_labels = df['failureType'].values

    # 🔥 Clean labels properly
    clean_labels = []
    for lbl in raw_labels:
        if isinstance(lbl, (list, tuple)):
            clean_labels.append(lbl[0])
        elif isinstance(lbl, np.ndarray):
            clean_labels.append(lbl.item() if lbl.size == 1 else lbl[0])
        else:
            clean_labels.append(lbl)

    labels = np.array(clean_labels)

    return wafer_maps, labels


# Encode string labels → integers
def encode_labels(labels):
    le = LabelEncoder()
    encoded_labels = le.fit_transform(labels)
    return encoded_labels, le


# Remove empty wafer maps
def filter_valid_data(wafer_maps, labels):
    filtered_maps = []
    filtered_labels = []

    for wm, lbl in zip(wafer_maps, labels):
        if np.sum(wm) > 0:
            filtered_maps.append(wm)
            filtered_labels.append(lbl)

    return filtered_maps, np.array(filtered_labels)