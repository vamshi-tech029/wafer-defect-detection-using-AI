import torch
import numpy as np
from src.model import get_model

model = get_model(num_classes=8)
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# fake inputs for all classes
for i in range(8):
    x = torch.randn(1, 1, 64, 64)

    with torch.no_grad():
        out = model(x)
        pred = torch.argmax(out, dim=1).item()

    print("Input test", i, "→", pred)