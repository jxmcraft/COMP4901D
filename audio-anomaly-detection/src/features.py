import librosa
import numpy as np

def extract_mel_spectrogram(audio_data, sr=16000, n_mels=64, n_fft=1024, hop_length=512):
    """
    Converts 1D audio waveform into a 2D Log-Mel-Spectrogram.
    Returns array of shape (n_mels, time_frames).
    """
    # Create mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio_data, 
        sr=sr, 
        n_mels=n_mels, 
        n_fft=n_fft, 
        hop_length=hop_length
    )
    
    # Convert to log scale (decibels) which is closer to human perception
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Normalize between 0 and 1 for the Neural Network
    min_val = log_mel_spec.min()
    max_val = log_mel_spec.max()
    
    if max_val - min_val > 0:
        log_mel_spec = (log_mel_spec - min_val) / (max_val - min_val)
    
    return log_mel_spec

def pad_or_truncate_spectrogram(spectrogram, fixed_width=32):
    """
    Ensures the spectrogram has a fixed width (time frames) to feed into the CNN.
    """
    _, current_width = spectrogram.shape
    if current_width < fixed_width:
        # Pad with zeros
        pad_width = fixed_width - current_width
        spectrogram = np.pad(spectrogram, ((0, 0), (0, pad_width)), mode='constant')
    elif current_width > fixed_width:
        # Truncate
        spectrogram = spectrogram[:, :fixed_width]
    return spectrogram
