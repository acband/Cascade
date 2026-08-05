import torch
import numpy as np
import torch.nn as nn

ARCH = 'dense'
GEN = 2

# 1. Recreate the exact same architecture
class CascadeNNUE(nn.Module):
    def __init__(self):
        super(CascadeNNUE, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Tanh()
        )

# 2. Load your trained weights
model = CascadeNNUE()
model.load_state_dict(torch.load(f"NNUEs/cascade_nnue_{ARCH}_{GEN}.pth", weights_only=True))
model.eval()

# 3. Extract weights and biases as NumPy arrays
weights = {}
layer_idx = 1
for layer in model.network:
    if isinstance(layer, nn.Linear):
        weights[f'w{layer_idx}'] = layer.weight.detach().numpy()
        weights[f'b{layer_idx}'] = layer.bias.detach().numpy()
        layer_idx += 1

# 4. Save into a single compressed .npz file
np.savez(f"weights/nnue_weights_{ARCH}_{GEN}.npz", **weights)
print(f"Successfully extracted weights to nnue_weights_{ARCH}_{GEN}.npz")