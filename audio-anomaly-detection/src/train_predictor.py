import glob
import os

import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from features import extract_mel_spectrogram, pad_or_truncate_spectrogram
from models.predictor import MelFramePredictor


class NextFrameDataset(Dataset):
    def __init__(self, folder_path, chunk_duration=1.0, sr=16000, fixed_width=32):
        self.inputs = []
        self.targets = []

        wav_files = glob.glob(os.path.join(folder_path, "*.wav"))
        print(f"Found {len(wav_files)} files in {folder_path}")

        chunk_samples = int(chunk_duration * sr)

        for file in wav_files:
            y, _ = librosa.load(file, sr=sr)
            for i in range(0, len(y) - chunk_samples, chunk_samples):
                chunk = y[i : i + chunk_samples]
                mel_spec = extract_mel_spectrogram(chunk, sr=sr)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=fixed_width)

                # mel_spec: [n_mels, time_frames] -> seq: [time_frames, n_mels]
                seq = mel_spec.T.astype(np.float32)
                x = seq[:-1]
                y_target = seq[1:]

                self.inputs.append(x)
                self.targets.append(y_target)

        self.inputs = np.array(self.inputs, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)

        print(
            f"Generated {len(self.inputs)} sequences with shape "
            f"{self.inputs.shape[1:]} for prediction training."
        )

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return torch.from_numpy(self.inputs[idx]), torch.from_numpy(self.targets[idx])


def train_predictor():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    dataset = NextFrameDataset("data/normal")
    if len(dataset) == 0:
        print("Error: No normal data found in data/normal. Please run record_data.py first.")
        return

    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = MelFramePredictor(n_mels=64, hidden_size=128, num_layers=2).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    epochs = 40

    print("Starting predictor training...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        model.train()

        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.6f}")

    os.makedirs("weights", exist_ok=True)
    torch.save(model.state_dict(), "weights/predictor.pth")
    print("Training complete. Model saved to weights/predictor.pth")


if __name__ == "__main__":
    train_predictor()
