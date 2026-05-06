import numpy as np
import torch
import json
import random
import cv2
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset import WaferDataset
from src.train import train_model
from src.evaluate import evaluate_model
from src.data_loader import load_wafer_data, encode_labels, filter_valid_data


# =====================
# VISUAL TEST FUNCTION
# =====================
def test_random_samples(model, X_test, y_test):

    class_names = [
        "Center", "Donut", "Edge-Loc", "Edge-Ring",
        "Loc", "Random", "Scratch", "Near-full"
    ]

    model.eval()
    correct = 0

    for i in range(10):
        idx = random.randint(0, len(X_test) - 1)

        sample = X_test[idx]
        actual = y_test[idx]

        # save image
        filename = f"sample_{i}.png"
        plt.imshow(sample, cmap='gray')
        plt.title(class_names[actual])
        plt.savefig(filename)
        plt.close()

        # 🔥 SAME PIPELINE AS TRAINING
        dataset = WaferDataset([sample], [0], augment=False)
        img, _ = dataset[0]
        img = img.unsqueeze(0)

        with torch.no_grad():
            output = model(img)
            pred = torch.argmax(output, dim=1).item()

        print(f"\nSample {i+1}")
        print("Predicted:", pred, "-", class_names[pred])
        print("Actual   :", actual, "-", class_names[actual])

        if pred == actual:
            correct += 1

    print(f"\nAccuracy: {correct}/10")


# =====================
# MAIN FUNCTION
# =====================
def main():

    # =====================
    # LOAD DATA
    # =====================
    wafer_maps, labels = load_wafer_data("data/raw/WM811K.pkl")

    labels, label_encoder = encode_labels(labels)
    wafer_maps, labels = filter_valid_data(wafer_maps, labels)

    print("Total samples:", len(wafer_maps))

    # =====================
    # REMOVE 'none' CLASS
    # =====================
    clean_maps = []
    clean_labels = []

    for wm, lbl in zip(wafer_maps, labels):
        if lbl == 8:
            continue

        clean_maps.append(np.array(wm, dtype=np.float32))
        clean_labels.append(lbl)

    wafer_maps = clean_maps
    labels = np.array(clean_labels)

    print("After cleaning:", np.unique(labels))

    # =====================
    # REMAP LABELS (IMPORTANT)
    # =====================
    unique_classes = np.unique(labels)
    mapping = {int(old): int(new) for new, old in enumerate(unique_classes)}

    labels = np.array([mapping[int(l)] for l in labels])

    print("Remapped classes:", np.unique(labels))

    # save mapping
    with open("class_mapping.json", "w") as f:
        json.dump(mapping, f)

    # =====================
    # TRAIN TEST SPLIT
    # =====================
    X_train, X_test, y_train, y_test = train_test_split(
        wafer_maps,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42
    )

    print("Train:", len(X_train), "Test:", len(X_test))

    # =====================
    # DATASET
    # =====================
    train_dataset = WaferDataset(X_train, y_train, augment=True)
    test_dataset = WaferDataset(X_test, y_test, augment=False)

    # =====================
    # 🔥 WEIGHTED SAMPLER
    # =====================
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / (class_counts + 1e-6)

    sample_weights = class_weights[y_train]

    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    # =====================
    # DATALOADERS
    # =====================
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        sampler=sampler,
        num_workers=2
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=2
    )

    # =====================
    # 🔍 SANITY CHECK
    # =====================
    sample_img, _ = train_dataset[0]
    print("Sanity check:", sample_img.min().item(), sample_img.max().item(), sample_img.shape)

    # =====================
    # TRAIN
    # =====================
    num_classes = len(unique_classes)
    model = train_model(train_loader, num_classes)

    # =====================
    # SAVE MODEL
    # =====================
    torch.save(model.state_dict(), "model.pth")
    print("Model saved!")

    # =====================
    # EVALUATE
    # =====================
    evaluate_model(model, test_loader)

    # =====================
    # VISUAL TEST
    # =====================
    test_random_samples(model, X_test, y_test)


# =====================
# ENTRY POINT (CRITICAL FOR WINDOWS)
# =====================
if __name__ == "__main__":
    main()