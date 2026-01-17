import numpy as np
import soundfile as sf
import os
import sys
from audiff.core.diff import AudioDiff

def create_sine_wave(freq, duration, sr=22050):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return 0.5 * np.sin(2 * np.pi * freq * t)

def run_test():
    # 1. Generate Base Audio (File 1)
    sr = 22050
    # 5 seconds of 440hz
    y1 = create_sine_wave(440, 5.0, sr)
    
    # 2. Generate Modified Audio (File 2)
    # 0-2s: Same
    # 2-3s: Louder
    # 3-5s: Same
    y2 = y1.copy()
    y2[int(2*sr):int(3*sr)] *= 2.0 # Double amplitude (6dB boost)
    
    os.makedirs('tmp_test', exist_ok=True)
    f1 = 'tmp_test/test_base.wav'
    f2 = 'tmp_test/test_mod.wav'
    
    sf.write(f1, y1, sr)
    sf.write(f2, y2, sr)
    
    print(f"Generated {f1} and {f2}")
    
    # 3. Run Audiff
    print("Running AudioDiff...")
    try:
        diff = AudioDiff(f1, f2, sr=sr)
        diff.compute()
        results = diff.report()
        
        print("\nResults:")
        for seg in results:
            print(f"[{seg.start_time:.2f} - {seg.end_time:.2f}] {seg.type} {seg.details}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_test()
