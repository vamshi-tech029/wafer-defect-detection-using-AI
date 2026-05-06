import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from src.loss import FocalLoss

def train_model(train_loader, num_classes, epochs=8):

    from src.model import get_model
    model = get_model(num_classes)

    # =====================
    # CLASS WEIGHTS
    # =====================
    labels = train_loader.dataset.labels
    class_counts = np.bincount(labels)
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = torch.tensor(class_weights, dtype=torch.float)

    # =====================
    # LOSS
    # =====================
    criterion = FocalLoss(alpha=class_weights, gamma=2)

    optimizer = optim.Adam(model.parameters(), lr=0.0003)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

    return model