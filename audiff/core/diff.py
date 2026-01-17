import numpy as np
import librosa
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from audiff.core.loader import load_audio, preprocess_audio, calculate_loudness
from audiff.core.sequence_aligner import SequenceAligner, AlignmentBlock

@dataclass
class DiffSegment:
    start_time: float
    end_time: float
    type: str  # 'MATCH', 'INSERT', 'DELETE', 'MODIFIED'
    details: dict

class AudioDiff:
    def __init__(self, ref_path: str, tgt_path: str, sr: int = 22050):
        self.ref_path = ref_path
        self.tgt_path = tgt_path
        
        # Load and Preprocess
        self.y_ref, self.sr = load_audio(ref_path, sr=sr)
        self.y_tgt, self.sr = load_audio(tgt_path, sr=sr)
        
        # Preprocess (resample, mono)
        self.y_ref = preprocess_audio(self.y_ref, self.sr)
        self.y_tgt = preprocess_audio(self.y_tgt, self.sr)
        
        # Features
        self.hop_length = 512
        self.n_mfcc = 20
        self.mfcc_ref = None
        self.mfcc_tgt = None
        
        self.segments: List[DiffSegment] = []
        
    def _blockize(self, y: np.ndarray, block_dur=0.1) -> List[AlignmentBlock]:
        """Convert audio to feature blocks"""
        block_len = int(block_dur * self.sr)
        
        blocks = []
        n_blocks = len(y) // block_len
        
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=self.n_mfcc, hop_length=self.hop_length)
        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)
        
        for i in range(n_blocks + 1):
            start_samp = i * block_len
            end_samp = min(len(y), (i+1) * block_len)
            if start_samp >= len(y): break
            
            # Map samples to frames
            start_frame = start_samp // self.hop_length
            end_frame = end_samp // self.hop_length
            
            if start_frame >= mfcc.shape[1]: break
            end_frame = min(end_frame, mfcc.shape[1])
            
            if start_frame == end_frame: continue
            
            # Aggregate features
            block_mfcc = np.mean(mfcc[:, start_frame:end_frame], axis=1)
            
            block_rms = np.mean(rms[:, start_frame:end_frame])
            
            blocks.append(AlignmentBlock(
                index=i,
                time_start=start_samp / self.sr,
                time_end=end_samp / self.sr,
                features=block_mfcc,
                rms=block_rms
            ))
        return blocks

    def compute(self):
        """
        Main diff calculation pipeline using V2 Block Aligner.
        """
        # 1. Blockize
        ref_blocks = self._blockize(self.y_ref)
        tgt_blocks = self._blockize(self.y_tgt)
        
        # 2. Align
        aligner = SequenceAligner()
        ops_path = aligner.align(ref_blocks, tgt_blocks)
        
        # 3. Analyze Path
        self._analyze_alignment(ops_path, ref_blocks, tgt_blocks)
        
    def _analyze_alignment(self, ops_path, ref_blocks, tgt_blocks):
        """
        Convert alignment path to DiffSegments using windowed slope analysis.
        """
        # 1. Convert ops to continuous coordinate path (r, t)
        coords = []
        
        curr_r, curr_t = 0, 0
        coords.append((0, 0))
        
        for op, r, t in ops_path:
            if r is not None: curr_r = r
            if t is not None: curr_t = t

            c_r = r if r is not None else coords[-1][0]
            c_t = t if t is not None else coords[-1][1]
            coords.append((c_r, c_t))
            
        path_arr = np.array(coords)
        
        # 2. Sliding Window Analysis
        window = 10 # blocks (~1.0s with 0.1s block)
        
        for k in range(len(ops_path)):
            op, i, j = ops_path[k]
            
            # Simple state from Op
            state = op # 'MATCH', 'INSERT', 'DELETE'
            details = {}
            
            # Bounds for window
            start_k = max(0, k - window)
            end_k = min(len(coords) - 1, k + window)
            
            # Refine slope logic to handle edges better
            p_start = coords[start_k]
            p_end = coords[end_k]
            
            dr = p_end[0] - p_start[0]
            dt = p_end[1] - p_start[1]
            
            slope = 1.0
            if dr > 0:
                slope = dt / dr
            elif dt > 0:
                slope = 100.0 # Vertical
            
            speed_ratio = 1.0 / slope if slope > 0 else 100.0
            
            # Define Speed Thresholds
            is_speed_change = False
            if abs(speed_ratio - 1.0) > 0.15: # 15% tolerance
                # Check if it is extreme (Cut)
                if 0.25 < speed_ratio < 4.0:
                    is_speed_change = True
            
            if is_speed_change:
                state = 'MODIFIED'
                details['speed_ratio'] = float(speed_ratio)
            
            # Loudness Check
            if op == 'MATCH':
                rb = ref_blocks[i]
                tb = tgt_blocks[j]
                
                db_ref = librosa.amplitude_to_db(np.array([rb.rms]))[0]
                db_tgt = librosa.amplitude_to_db(np.array([tb.rms]))[0]
                diff_db = db_tgt - db_ref
                
                if abs(diff_db) > 2.0:
                    if state == 'MATCH': state = 'MODIFIED'
                    details['loudness_diff'] = float(diff_db)
            
            # Time Range
            t_start, t_end = 0.0, 0.0
            
            if i is not None:
                rb = ref_blocks[i]
                t_start = rb.time_start
                t_end = rb.time_end
            elif j is not None:
                # INSERT / Anchor logic (Approximate)
                t_start = tgt_blocks[j].time_start # Use Tgt time for Insert visibility
                t_end = tgt_blocks[j].time_end
                
                # Correction: diff reporting usually expects REF time base for continuity.
                # But for INSERT, strictly it's "extra".
                # For robust merging, ensure monotonic time usually helps.
                # Let's use the last known REF time if possible? 
                # For now keeping block time is okay for list, merge logic handles gaps.
                
                # Check previous segment end?
                if self.segments:
                     t_start = max(t_start, self.segments[-1].end_time)
                     t_end = max(t_end, t_start + (tgt_blocks[j].time_end - tgt_blocks[j].time_start))

            self.segments.append(DiffSegment(t_start, t_end, state, details))

    def report(self):
        """
        Refine and report segments.
        Performs post-processing to merge fragmented segments.
        """
        if not self.segments:
            return []

        # Pass 1: Initial Merge (Adjacent & Similar)
        merged = []
        if self.segments:
            merged.append(self.segments[0])
            
        for i in range(1, len(self.segments)):
            prev = merged[-1]
            curr = self.segments[i]
            
            GAP_TOLERANCE = 0.3
            is_same_type = (prev.type == curr.type)
            gap = curr.start_time - prev.end_time
            
            should_merge = False
            
            if is_same_type:
                if abs(gap) < GAP_TOLERANCE:
                     should_merge = True

            # Check details for MODIFIED
            if should_merge and prev.type == 'MODIFIED':
                s1 = prev.details.get('speed_ratio')
                s2 = curr.details.get('speed_ratio')
                
                if s1 is not None and s2 is not None:
                    if abs(s1 - s2) > 0.25: should_merge = False
                elif (s1 is None) != (s2 is None):
                    should_merge = False
                
                if should_merge:
                    l1 = prev.details.get('loudness_diff', 0.0)
                    l2 = curr.details.get('loudness_diff', 0.0)
                    if s1 is None: # Only loud diff
                         if abs(l1 - l2) > 3.0: should_merge = False

            if should_merge:
                # Merge
                dur_p = max(0, prev.end_time - prev.start_time)
                dur_c = max(0, curr.end_time - curr.start_time)
                total_dur = dur_p + dur_c
                
                prev.end_time = curr.end_time
                
                # Merge details (weighted average)
                if 'speed_ratio' in prev.details and 'speed_ratio' in curr.details:
                    s1 = prev.details['speed_ratio']
                    s2 = curr.details['speed_ratio']
                    if total_dur > 0:
                        prev.details['speed_ratio'] = (s1 * dur_p + s2 * dur_c) / total_dur

                if 'loudness_diff' in prev.details:
                    l1 = prev.details['loudness_diff']
                    l2 = curr.details.get('loudness_diff', 0.0)
                    if total_dur > 0:
                        prev.details['loudness_diff'] = (l1 * dur_p + l2 * dur_c) / total_dur
            else:
                merged.append(curr)

        # Pass 2: Noise Filtering / Short Segment Smoothing
        final_segments = []
        MIN_DURATION = 0.5 # Seconds
        
        if merged:
            final_segments.append(merged[0])
            
        for i in range(1, len(merged)):
            curr = merged[i]
            prev = final_segments[-1]
            
            # Check if current is noise?
            dur = curr.end_time - curr.start_time
            
            if dur < MIN_DURATION:
                # Attempt to absorb into previous if plausible
                # Or just keep it if it's a distinct DELETE/INSERT
                
                absorbed = False
                if prev.type == 'MODIFIED' and curr.type == 'MODIFIED':
                    # Absorb
                    dur_p = prev.end_time - prev.start_time
                    total = dur_p + dur
                    prev.end_time = curr.end_time
                    
                    # Avg details
                    for k in ['speed_ratio', 'loudness_diff']:
                        if k in prev.details and k in curr.details:
                             v1 = prev.details[k]
                             v2 = curr.details[k]
                             prev.details[k] = (v1 * dur_p + v2 * dur) / total
                    absorbed = True
                
                elif prev.type == 'MATCH' and curr.type == 'MODIFIED':
                     # If it's a blip diff in a match, ignore it? 
                     # Only if diff is small?
                     # User said "average the changes". 
                     # If we merge into MATCH, we effectively discard the details?
                     # Let's just extend the MATCH time.
                     prev.end_time = curr.end_time
                     absorbed = True
                elif prev.type == 'MODIFIED' and curr.type == 'MATCH':
                     # Extend modified?
                     # Probably noise in the modification.
                     prev.end_time = curr.end_time
                     # Dilute the modification stats slightly? 
                     # Assume MATCH has 0 diff.
                     dur_p = prev.end_time - curr.end_time # (reverting prev add) - wait
                     # actually prev.end updated.
                     
                     # Simple logic: If short match inside modified, treat as modified.
                     absorbed = True

                if not absorbed:
                     final_segments.append(curr)
            else:
                final_segments.append(curr)

        return final_segments
