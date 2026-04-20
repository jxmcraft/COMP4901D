import librosa
import numpy as np

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_N_MELS = 64
DEFAULT_N_FFT = 1024
DEFAULT_HOP_LENGTH = 512
DEFAULT_FIXED_WIDTH = 32


def extract_mel_spectrogram(
    audio_data: np.ndarray,
    sr: int = DEFAULT_SAMPLE_RATE,
    n_mels: int = DEFAULT_N_MELS,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int = DEFAULT_HOP_LENGTH,
) -> np.ndarray:
    """Convert 1D audio waveform into normalized log-mel spectrogram."""
    mel_spec = librosa.feature.melspectrogram(
        y=audio_data,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft, 
        hop_length=hop_length,
    )

    # Log scale aligns better with human loudness perception.
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

    min_val = log_mel_spec.min()
    max_val = log_mel_spec.max()

    if max_val - min_val > 0:
        log_mel_spec = (log_mel_spec - min_val) / (max_val - min_val)

    return log_mel_spec


def pad_or_truncate_spectrogram(
    spectrogram: np.ndarray,
    fixed_width: int = DEFAULT_FIXED_WIDTH,
) -> np.ndarray:
    """Ensure spectrogram has exactly `fixed_width` time frames."""
    _, current_width = spectrogram.shape

    if current_width < fixed_width:
        pad_width = fixed_width - current_width
        spectrogram = np.pad(spectrogram, ((0, 0), (0, pad_width)), mode="constant")
    elif current_width > fixed_width:
        spectrogram = spectrogram[:, :fixed_width]

    return spectrogram
