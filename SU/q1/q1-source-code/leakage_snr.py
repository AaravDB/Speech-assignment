
import torch
import math
import matplotlib.pyplot as plt
from mfcc_manual import apply_window # Importing your custom function from Deliverable 1

def calculate_leakage_and_snr(frame: torch.Tensor, window_type: str = 'hamming') -> tuple:
    """
    Applies a window, computes the FFT, and calculates Spectral Leakage and SNR.
    
    Args:
        frame (torch.Tensor): A 1D tensor of a single audio frame.
        window_type (str): 'hamming', 'hanning', or 'rectangular'.
        
    Returns:
        tuple: (leakage_percentage, snr_db, magnitude_spectrum)
    """
    # 1. Prepare the frame (add batch dimension for apply_window)
    frame_2d = frame.unsqueeze(0)
    
    # 2. Apply the window
    windowed_frame = apply_window(frame_2d, window_type).squeeze(0)
    
    # 3. Compute FFT to get the magnitude spectrum
    # We use a larger N_FFT to get a high-resolution view of the side lobes
    n_fft = 1024 
    spectrum = torch.abs(torch.fft.rfft(windowed_frame, n=n_fft))
    
    # 4. Find the main lobe (the peak frequency)
    peak_idx = torch.argmax(spectrum)
    
    # Define the "Main Lobe" as the peak and a few bins on either side
    lobe_width = 3
    start_idx = max(0, peak_idx - lobe_width)
    end_idx = min(len(spectrum), peak_idx + lobe_width + 1)
    
    # Calculate Power
    power_spectrum = spectrum ** 2
    total_power = torch.sum(power_spectrum)
    main_lobe_power = torch.sum(power_spectrum[start_idx:end_idx])
    
    # The "Noise" is the energy that leaked outside the main lobe
    leakage_power = total_power - main_lobe_power
    
    # 5. Calculate Metrics
    # Leakage Percentage
    leakage_pct = (leakage_power / total_power) * 100.0
    
    # Signal-to-Noise Ratio (SNR) in Decibels
    # Prevent log(0) by adding a tiny epsilon
    snr_db = 10.0 * torch.log10((main_lobe_power + 1e-10) / (leakage_power + 1e-10))
    
    return leakage_pct.item(), snr_db.item(), spectrum

def generate_comparison_report(frame: torch.Tensor, sample_rate: int):
    """
    Generates the comparison table and plots for the three windows.
    """
    windows = ['rectangular', 'hamming', 'hanning']
    results = {}
    
    plt.figure(figsize=(12, 6))
    
    print("-" * 50)
    print(f"{'Window Type':<15} | {'Leakage (%)':<15} | {'SNR (dB)':<15}")
    print("-" * 50)
    
    for w in windows:
        leakage, snr, spectrum = calculate_leakage_and_snr(frame, w)
        results[w] = {'leakage': leakage, 'snr': snr}
        
        # Print table row
        print(f"{w.capitalize():<15} | {leakage:<15.2f} | {snr:<15.2f}")
        
        # Convert spectrum to Decibels for plotting, keeping it on CPU
        spectrum_db = 20 * torch.log10(spectrum + 1e-10).cpu().numpy()
        
        # Create frequency axis
        freqs = torch.linspace(0, sample_rate / 2, len(spectrum_db)).numpy()
        
        plt.plot(freqs, spectrum_db, label=w.capitalize(), alpha=0.8)

    print("-" * 50)
    
    # Format the Plot
    plt.title("Spectral Leakage Comparison (Magnitude Spectrum)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.xlim(0, sample_rate / 4) # Zoom in on the lower frequencies to see the lobes clearly
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()
