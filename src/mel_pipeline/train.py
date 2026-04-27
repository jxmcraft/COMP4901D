import os
import glob
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from models.autoencoder import ConvAutoencoder
from features import extract_mel_spectrogram, pad_or_truncate_spectrogram


SAMPLE_RATE = 16000
CHUNK_DURATION_SECONDS = 1.0
FIXED_MEL_WIDTH = 32
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 50
NORMAL_DATA_DIR = "audio/training_audio"
MODEL_OUTPUT_PATH = "saved_models/mel/autoencoder.pth"


class AudioChunkDataset(Dataset):
    """Dataset of fixed-size mel spectrogram chunks for reconstruction training."""

    def __init__(
        self,
        folder_path: str,
        chunk_duration: float = CHUNK_DURATION_SECONDS,
        sample_rate: int = SAMPLE_RATE,
        fixed_width: int = FIXED_MEL_WIDTH,
    ) -> None:
        self.samples = []

        wav_files = glob.glob(os.path.join(folder_path, "*.wav"))
        print(f"Found {len(wav_files)} files in {folder_path}")
        chunk_samples = int(chunk_duration * sample_rate)

        for wav_file in wav_files:
            waveform, _ = librosa.load(wav_file, sr=sample_rate)
            for i in range(0, len(waveform) - chunk_samples, chunk_samples):
                chunk = waveform[i : i + chunk_samples]
                mel_spec = extract_mel_spectrogram(chunk, sr=sample_rate)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=fixed_width)

                # Add channel dimension: [mels, frames] -> [1, mels, frames].
                self.samples.append(np.expand_dims(mel_spec, axis=0))

        self.samples = np.array(self.samples, dtype=np.float32)
        print(
            f"Generated {len(self.samples)} chunks of duration "
            f"{chunk_duration}s for training."
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.tensor(self.samples[idx])


def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    dataset = AudioChunkDataset(NORMAL_DATA_DIR)
    if len(dataset) == 0:
        print("Error: No normal data found in audio/training_audio. Please run record_data.py first.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = ConvAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Starting training...")
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()

            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {avg_loss:.6f}")

    os.makedirs("weights", exist_ok=True)
    torch.save(model.state_dict(), MODEL_OUTPUT_PATH)
    print(f"Training complete. Model saved to {MODEL_OUTPUT_PATH}")

if __name__ == "__main__":
    train()
