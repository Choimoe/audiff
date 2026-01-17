import librosa
import numpy as np

def extract_features(y: np.ndarray, sr: int, n_mfcc: int = 13, hop_length: int = 512) -> np.ndarray:
    """
    Extract MFCC features for alignment.
    
    Args:
        y: Audio time series.
        sr: Sampling rate.
        n_mfcc: Number of MFCCs to extract.
        hop_length: Hop length for STFT.
        
    Returns:
        MFCC matrix (n_mfcc, t).
    """
    # Using MFCCs is generally robust for alignment of speech and music
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    return mfcc

def calculate_loudness(y: np.ndarray, hop_length: int = 512) -> np.ndarray:
    """
    Calculate RMS energy (loudness) profile.
    
    Args:
        y: Audio time series.
        hop_length: Hop length.
        
    Returns:
        RMS energy array (1, t).
    """
    return librosa.feature.rms(y=y, hop_length=hop_length)

def calculate_chroma(y: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """
    Extract Chroma features (useful for musical content differences).
    """
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
