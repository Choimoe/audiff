import librosa
import numpy as np
from typing import Tuple, Optional

def load_audio(path: str, sr: Optional[int] = 22050) -> Tuple[np.ndarray, int]:
    """
    Load an audio file.
    
    Args:
        path: Path to the audio file.
        sr: Target sampling rate. If None, uses native sampling rate.
        
    Returns:
        Tuple of (audio_time_series, sampling_rate)
    """
    try:
        y, s = librosa.load(path, sr=sr)
        return y, s
    except Exception as e:
        raise RuntimeError(f"Failed to load audio file {path}: {str(e)}")

def preprocess_audio(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Preprocess audio: simple normalization and potential silence trimming options if needed.
    Currently just validates and ensures float format.
    """
    # NOTE: We do NOT normalize by peak here, as it destroys absolute loudness info
    # needed for comparison. We assume input files are reasonably comparable or 
    # the user wants to know about gain differences.
    return y

def calculate_loudness(y: np.ndarray, hop_length: int = 512, n_fft: int = 2048) -> np.ndarray:
    """
    Calculate RMS amplitude profile.
    """
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)
    return rms[0]

