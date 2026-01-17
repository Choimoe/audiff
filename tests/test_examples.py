import os
from audiff.core.diff import AudioDiff
from rich.console import Console

console = Console(file=open("test_results.txt", "w"), force_terminal=False)

def run_test_pair(file1, file2, expected_type=None):
    base_dir = r"f:/CS/Project/audiff/tests/example"
    path1 = os.path.join(base_dir, file1)
    path2 = os.path.join(base_dir, file2)
    
    if not os.path.exists(path1) or not os.path.exists(path2):
        console.print(f"Missing file: {path1} or {path2}")
        return

    console.print(f"\nComparing: {file1} vs {file2}")
    try:
        # Use lower SR for speed
        diff = AudioDiff(path1, path2, sr=16000)
        diff.compute()
        segments = diff.report()
        
        match_count = sum(1 for s in segments if s.type == 'MATCH')
        diff_count = sum(1 for s in segments if s.type != 'MATCH')
        
        console.print(f"Segments: {len(segments)} (Match: {match_count}, Diff: {diff_count})")
        for s in segments:
            if s.type != 'MATCH':
                 console.print(f"  [{s.start_time:.2f}-{s.end_time:.2f}] {s.type} {s.details}")
            # else:
            #      console.print(f"  [{s.start_time:.2f}-{s.end_time:.2f}] MATCH")
                 
    except Exception as e:
        console.print(f"Error: {e}")
        import traceback
        console.print(traceback.format_exc())

if __name__ == "__main__":
    console.print("Starting Tests...")
    # Test 1: Cross-format (MP3 vs WAV)
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_wav_44100hz_1411kbs.wav")
    
    # Test 2: Speed Change (1.25x)
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_mp3_speed_1.25x.mp3")

    # Test 3: Trimming (10s-30s retained)
    # Test 3: Trimming (10s-30s retained)
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_mp3_trim_10s_30s.mp3")

    # Test 4: Formats (M4A vs MP3)
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_aac_44100hz_256kbs.m4a")

    # Test 5: Formats (FLAC vs WAV)
    run_test_pair("example_wav_44100hz_1411kbs.wav", "example_flac_44100hz_lossless.flac")

    # Test 6: Formats (OPUS vs MP3)
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_opus_48000hz_156kbs.opus")

    # Test 7: Formats (OGG vs MP3)
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_vorbis_44100hz_q6.ogg")

    # Test 8: Speed 0.8x
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_mp3_speed_0.8x.mp3")

    # Test 9: Speed 0.8x (Pitch Preserved) - Should behave same as Speed 0.8x for alignment
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_mp3_speed_0.8x_pitch_preserved.mp3")

    # Test 10: Complex (0.8x Speed + Trim 5s-20s)
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_mp3_speed_0.8x_trim_5s_20s.mp3")

    # Test 11: Trim Precise
    run_test_pair("example_mp3_44100hz_256kbs.mp3", "example_mp3_trim_precise_10s_30s.mp3")

