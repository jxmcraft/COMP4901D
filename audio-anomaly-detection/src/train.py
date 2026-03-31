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

class AudioDataset(Dataset):
    def __init__(self, folder_path, chunk_duration=1.0, sr=16000):
        self.samples = []
        
        # Load all wav files in the folder
        wav_files = glob.glob(os.path.join(folder_path, '*.wav'))
        print(f"Found {len(wav_files)} files in {folder_path}")
        
        chunk_samples = int(chunk_duration * sr)
        
        for file in wav_files:
            # Load audio
            y, _ = librosa.load(file, sr=sr)
            
            # Slice into chunks (e.g., 1-second each)
            for i in range(0, len(y) - chunk_samples, chunk_samples):
                chunk = y[i : i + chunk_samples]
                
                # Extract feature
                mel_spec = extract_mel_spectrogram(chunk, sr=sr)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=32)
                
                # Expand dims to act as 1 "Channel" (like a grayscale image)
                mel_spec = np.expand_dims(mel_spec, axis=0) 
                self.samples.append(mel_spec)
                
        self.samples = np.array(self.samples, dtype=np.float32)
        print(f"Generated {len(self.samples)} chunks of duration {chunk_duration}s for training.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx])

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    # 1. Prepare Dataset (Train ONLY on normal data)
    dataset = AudioDataset('data/normal')
    if len(dataset) == 0:
        print("Error: No normal data found in 'data/normal'. Please run record_data.py first.")
        return
        
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 2. Init Model
    model = ConvAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 50
    
    # 3. Training Loop
    print("Starting training...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass: Autoencoder tries to reconstruct the input
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(dataloader)
        if (epoch+1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")
            
    # 4. Save the trained weights
    os.makedirs('weights', exist_ok=True)
    torch.save(model.state_dict(), 'weights/autoencoder.pth')
    print("Training complete. Model saved to weights/autoencoder.pth")

if __name__ == "__main__":
    train()
