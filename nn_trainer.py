import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob


class CascadeChunkDataset(Dataset):
    def __init__(self, npy_file_path):
        # Load the chunk lazily into virtual memory
        self.data = np.load(npy_file_path, mmap_mode='r')

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        row = self.data[idx]

        # The first 64 columns are the board array
        # Neural networks require float32 numbers for weight multiplication
        board = row[:64].astype(np.float32)

        # The 65th column is the Win/Loss/Draw label (-1, 0, 1)
        label = np.array([row[64]], dtype=np.float32)

        return torch.from_numpy(board), torch.from_numpy(label)


class CascadeNNUE(nn.Module):
    def __init__(self):
        super(CascadeNNUE, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.network(x)


def train_model(data_dir="dataset_chunks", epochs=1):
    # Setup hardware acceleration if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Initialize the model, loss function, and optimizer
    model = CascadeNNUE().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Retrieve all binary chunk files sorted by order
    chunk_files = sorted(glob.glob(os.path.join(data_dir, "*.npy")))

    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")

        for chunk_idx, chunk_file in enumerate(chunk_files):
            # Load only the current chunk into the Dataset
            dataset = CascadeChunkDataset(chunk_file)

            # Use a massive batch size (4096 or 8192) to saturate the GPU
            dataloader = DataLoader(dataset, batch_size=4096, shuffle=True)

            running_loss = 0.0

            for boards, labels in dataloader:
                boards = boards.to(device)
                labels = labels.to(device)

                # 1. Forward pass
                predictions = model(boards)

                # 2. Calculate loss
                loss = criterion(predictions, labels)

                # 3. Backpropagation
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            avg_loss = running_loss / len(dataloader)
            print(f"Chunk {chunk_idx + 1}/{len(chunk_files)} [{os.path.basename(chunk_file)}] - Loss: {avg_loss:.4f}")

    # Save the final model weights to a file
    torch.save(model.state_dict(), "cascade_nnue.pth")
    print("Training complete. Model saved to cascade_nnue.pth")


if __name__ == "__main__":
    train_model()