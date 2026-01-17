import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass

@dataclass
class AlignmentBlock:
    index: int
    time_start: float
    time_end: float
    features: np.ndarray
    rms: float

class SequenceAligner:
    """
    Implements a block-based alignment using a modified Needleman-Wunsch / LCS approach
    to robustly detect insertions, deletions (cuts), and matches.
    """
    def __init__(self, match_score=1.0, mismatch_penalty=-1.0, gap_penalty=-0.5):
        self.match_score = match_score
        self.mismatch_penalty = mismatch_penalty
        self.gap_penalty = gap_penalty
        
    def compute_similarity_matrix(self, ref_blocks: List[AlignmentBlock], tgt_blocks: List[AlignmentBlock]) -> np.ndarray:
        """
        Computes cosine similarity matrix between all blocks.
        """
        N = len(ref_blocks)
        M = len(tgt_blocks)
        
        # Stack features: (N, D) and (M, D)
        ref_feats = np.stack([b.features for b in ref_blocks])
        tgt_feats = np.stack([b.features for b in tgt_blocks])
        
        # Normalize
        ref_norm = np.linalg.norm(ref_feats, axis=1, keepdims=True) + 1e-8
        tgt_norm = np.linalg.norm(tgt_feats, axis=1, keepdims=True) + 1e-8
        
        ref_feats = ref_feats / ref_norm
        tgt_feats = tgt_feats / tgt_norm
        
        # Cosine similarity: (N, M)
        sim_matrix = np.dot(ref_feats, tgt_feats.T)
        return sim_matrix

    def align(self, ref_blocks: List[AlignmentBlock], tgt_blocks: List[AlignmentBlock]) -> List[Tuple[str, int, int]]:
        """
        Performs global alignment.
        Returns list of (operation, ref_idx, tgt_idx)
        Operations: 'MATCH', 'INSERT', 'DELETE'
        """
        N = len(ref_blocks)
        M = len(tgt_blocks)
        
        sim_matrix = self.compute_similarity_matrix(ref_blocks, tgt_blocks)
        
        # Score Matrix
        # D[i, j] is max score aligning first i refs and first j tgts
        D = np.zeros((N + 1, M + 1))
        
        # Backpointer Matrix: 0=Stop, 1=Diag(Match), 2=Up(Delete), 3=Left(Insert)
        ptr = np.zeros((N + 1, M + 1), dtype=int)
        
        # Initialize penalties for boundary gaps
        for i in range(1, N + 1):
            D[i, 0] = i * self.gap_penalty
            ptr[i, 0] = 2 # Up (Delete)
        for j in range(1, M + 1):
            D[0, j] = j * self.gap_penalty
            ptr[0, j] = 3 # Left (Insert)
            
        # Fill DP Table
        MATCH_THRESH = 0.7  # Similarity threshold to consider a match
        
        for i in range(1, N + 1):
            for j in range(1, M + 1):
                sim = sim_matrix[i-1, j-1]
                
                # Score for local match/mismatch
                if sim > MATCH_THRESH:
                    score = self.match_score * sim # Scale by quality of match
                else:
                    score = self.mismatch_penalty
                
                match = D[i-1, j-1] + score
                delete = D[i-1, j] + self.gap_penalty
                insert = D[i, j-1] + self.gap_penalty
                
                best = max(match, delete, insert)
                D[i, j] = best
                
                if best == match:
                    ptr[i, j] = 1
                elif best == delete:
                    ptr[i, j] = 2
                else:
                    ptr[i, j] = 3
                    
        # Traceback
        i, j = N, M
        path = []
        
        while i > 0 or j > 0:
            if ptr[i, j] == 1: # Diag / Match (or mismatch)
                # Check similarity again to decide if it's a true MATCH or a SUBSTITUTION (Modified)
                # But typically alignment treats diagonal as aligned.
                path.append(('MATCH', i-1, j-1))
                i -= 1
                j -= 1
            elif ptr[i, j] == 2: # Up / Delete (Ref had it, Tgt didn't)
                path.append(('DELETE', i-1, None))
                i -= 1
            elif ptr[i, j] == 3: # Left / Insert (Tgt has it, Ref didn't)
                path.append(('INSERT', None, j-1))
                j -= 1
            else: # Stop (shouldn't happen with proper initialization)
                break
                
        return path[::-1] # Reverse to chronological order
