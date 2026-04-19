import os
import torchaudio
import urllib.request
from privacymodule import BiometricObfuscator

# 1. Auto-discover ANY audio file in the input directory
demo_filepath = None
for root, dirs, files in os.walk('/kaggle/input'):
    for file in files:
        if file.endswith('.flac') or file.endswith('.wav'):
            demo_filepath = os.path.join(root, file)
            break
    if demo_filepath: break

# Fallback download if your Kaggle dataset isn't mounted correctly
if not demo_filepath:
    print("No audio found in /kaggle/input/. Downloading a tiny sample file...")
    demo_filepath = "/kaggle/working/sample.wav"
    urllib.request.urlretrieve("https://www2.cs.uic.edu/~i101/SoundFiles/StarWars3.wav", demo_filepath)

print(f"Using audio file: {demo_filepath}")

orig_dir = "/kaggle/working/q3/examples/original"
obf_dir = "/kaggle/working/q3/examples/obfuscated"

wav, sr = torchaudio.load(demo_filepath)
obfuscator = BiometricObfuscator(sample_rate=sr)
private_wav = obfuscator(wav, target_demographic="female_young")

torchaudio.save(os.path.join(orig_dir, "demo_01.wav"), wav, sr)
torchaudio.save(os.path.join(obf_dir, "demo_01.wav"), private_wav, sr)
print("Saved audio pairs to examples/ directory.")
