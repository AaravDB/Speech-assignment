import torch
import torch.nn as nn
import torchaudio.functional as F

class BiometricObfuscator(nn.Module):
    def __init__(self, sample_rate=16000):
        super().__init__()
        self.sr = sample_rate

    def forward(self, waveform, target_demographic="female_young"):
        if target_demographic == "female_young":
            return F.pitch_shift(waveform, self.sr, n_steps=4)
        elif target_demographic == "male_old":
            return F.pitch_shift(waveform, self.sr, n_steps=-3)
        return waveform
