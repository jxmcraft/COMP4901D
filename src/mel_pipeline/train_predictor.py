import argparse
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


SAMPLE_RATE = 16000
CHUNK_DURATION_SECONDS = 1.0
FIXED_MEL_WIDTH = 32
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 40
NORMAL_DATA_DIR = "audio/training_audio"
MODEL_OUTPUT_PATH = "saved_models/mel/predictor.pth"


class NextFrameDataset(Dataset):
    """Create (input_seq, next_step_target_seq) samples from wav chunks."""

    def __init__(
        self,
        folder_path: str,
        chunk_duration: float = CHUNK_DURATION_SECONDS,
        sample_rate: int = SAMPLE_RATE,
        fixed_width: int = FIXED_MEL_WIDTH,
    ) -> None:
        self.inputs = []
        self.targets = []

        wav_files = glob.glob(os.path.join(folder_path, "*.wav"))
        print(f"Found {len(wav_files)} files in {folder_path}")

        chunk_samples = int(chunk_duration * sample_rate)

        for wav_file in wav_files:
            waveform, _ = librosa.load(wav_file, sr=sample_rate)
            for i in range(0, len(waveform) - chunk_samples, chunk_samples):
                chunk = waveform[i : i + chunk_samples]
                mel_spec = extract_mel_spectrogram(chunk, sr=sample_rate)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=fixed_width)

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

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.inputs[idx]), torch.from_numpy(self.targets[idx])


def train_predictor(epochs: int = EPOCHS) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    dataset = NextFrameDataset(NORMAL_DATA_DIR)
    if len(dataset) == 0:
        print("Error: No normal data found in audio/training_audio. Please run record_data.py first.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = MelFramePredictor(n_mels=64, hidden_size=128, num_layers=2).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Starting predictor training ({epochs} epochs)...")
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
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.6f}")

    os.makedirs("weights", exist_ok=True)
    torch.save(model.state_dict(), MODEL_OUTPUT_PATH)
    print(f"Training complete. Model saved to {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM next-frame predictor on normal WAV chunks.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Training epochs (default: {EPOCHS}).",
    )
    args = parser.parse_args()
    train_predictor(epochs=max(1, args.epochs))
