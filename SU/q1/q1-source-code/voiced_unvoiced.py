
import torch
import numpy as np
import matplotlib.pyplot as plt
from mfcc_manual import frame_signal, apply_window

def compute_real_cepstrum(frames: torch.Tensor, n_fft: int = 1024) -> torch.Tensor:
    """
    Computes the real cepstrum of windowed audio frames.
    Math: IFFT(log(abs(FFT(signal))))
    """
    # 1. Compute FFT and get magnitude spectrum
    mag_spectrum = torch.abs(torch.fft.rfft(frames, n=n_fft))
    
    # 2. Log-compression (add epsilon to prevent log(0))
    log_mag = torch.log(mag_spectrum + 1e-10)
    
    # 3. Inverse FFT to get back to the quefrency domain (the cepstrum)
    # irfft assumes the input is a complex conjugate-symmetric spectrum (which rfft produces)
    cepstrum = torch.fft.irfft(log_mag, n=n_fft)
    
    return cepstrum

def detect_voicing(signal: torch.Tensor, sample_rate: int, 
                   frame_size: float = 0.025, frame_stride: float = 0.01,
                   pitch_min: float = 50.0, pitch_max: float = 500.0, 
                   threshold: float = 0.1) -> dict:
    """
    Segments an audio file into voiced and unvoiced sections using Cepstral peak picking.
    """
    # 1. Frame and window the signal
    frames = frame_signal(signal, sample_rate, frame_size, frame_stride)
    windowed_frames = apply_window(frames, 'hamming')
    
    # 2. Get the Cepstrum
    n_fft = 1024
    cepstrum = compute_real_cepstrum(windowed_frames, n_fft)
    
    # 3. Define the High-Quefrency region (Pitch search range)
    # Quefrency is in samples: q = sample_rate / frequency
    q_start = int(sample_rate / pitch_max) # Shortest period (highest pitch)
    q_end = int(sample_rate / pitch_min)   # Longest period (lowest pitch)
    
    is_voiced = []
    
    # 4. Analyze each frame for a pitch peak
    for i in range(cepstrum.size(0)):
        # Extract the pitch region for this frame
        pitch_region = cepstrum[i, q_start:q_end]
        
        # Find the maximum peak in this high-quefrency region
        peak_val = torch.max(pitch_region).item()
        
        # If the peak is strong enough, it's voiced
        if peak_val > threshold:
            is_voiced.append(1) # Voiced
        else:
            is_voiced.append(0) # Unvoiced / Silence
            
    return {
        "is_voiced": torch.tensor(is_voiced),
        "cepstrum": cepstrum,
        "q_start": q_start,
        "q_end": q_end,
        "frame_stride": frame_stride
    }

def plot_voicing_boundaries(signal: torch.Tensor, sample_rate: int, voicing_data: dict):
    """
    Visualizes the raw audio wave with voiced regions highlighted.
    """
    is_voiced = voicing_data["is_voiced"]
    frame_stride = voicing_data["frame_stride"]
    
    # Create a time axis for the raw signal
    time_axis = torch.arange(len(signal)) / sample_rate
    
    # Create a time axis for the frames
    frame_times = torch.arange(len(is_voiced)) * frame_stride
    
    plt.figure(figsize=(14, 4))
    plt.plot(time_axis.numpy(), signal.numpy(), label="Audio Signal", color="gray", alpha=0.7)
    
    # Highlight voiced regions
    # We use fill_between to create green overlays where speech is voiced
    for i, voiced in enumerate(is_voiced):
        if voiced == 1:
            start_time = i * frame_stride
            end_time = start_time + frame_stride
            plt.axvspan(start_time, end_time, color='green', alpha=0.3, lw=0)
            
    # Dummy plot just to get the legend to show the green highlight
    plt.axvspan(-1, -1, color='green', alpha=0.3, label="Voiced Region")
    
    plt.title("Voiced vs. Unvoiced Boundary Detection (Cepstrum Analysis)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.xlim(0, time_axis[-1].item())
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.show()
