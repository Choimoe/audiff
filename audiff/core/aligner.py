import librosa
import numpy as np
from typing import Tuple

def align_sequences(feature_ref: np.ndarray, feature_tgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
     Align two feature sequences using DTW.
    
    Args:
        feature_ref: Reference feature matrix (n_features, t_ref).
        feature_tgt: Target feature matrix (n_features, t_tgt).
        
    Returns:
        D: Accumulated cost matrix.
        wp: Warping path (n_steps, 2), where wp[i] = (index_ref, index_tgt).
    """
    # Using cosine distance for MFCCs usually works well
    D, wp = librosa.sequence.dtw(X=feature_ref, Y=feature_tgt, metric='cosine')
    # wp is reversed by librosa, so we flip it to be monotonic
    wp = wp[::-1]
    return D, wp

def calculate_speed_map(wp: np.ndarray, hop_length: int, sr: int) -> np.ndarray:
    """
    Calculate local speed variations based on the warping path slope.
    Slope > 1 means Target is slower (1 unit of Ref corresponds to >1 unit of Tgt).
    Slope < 1 means Target is faster.
    """
    # Simply diff the path
    # steps_ref = np.diff(wp[:, 0])
    # steps_tgt = np.diff(wp[:, 1])
    # Valid only where steps_ref > 0
    
    # For a smoother estimation, we might want to window this.
    # returning raw path for now.
    return wp
