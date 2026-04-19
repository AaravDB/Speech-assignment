
import torch
import torch.nn.functional as F
import math

def pre_emphasis(signal: torch.Tensor, alpha: float = 0.97) -> torch.Tensor:
    """
    Applies a pre-emphasis filter to the audio signal to amplify high frequencies.
    
    Args:
        signal (torch.Tensor): The 1D audio signal tensor.
        alpha (float): The pre-emphasis coefficient.
        
    Returns:
        torch.Tensor: The pre-emphasized signal.
    """
    # We append the first sample as is, then apply the difference equation
    return torch.cat([signal[0:1], signal[1:] - alpha * signal[:-1]])


def frame_signal(signal: torch.Tensor, sample_rate: int, frame_size: float = 0.025, frame_stride: float = 0.01) -> torch.Tensor:
    """
    Splits the 1D signal into 2D overlapping frames.
    
    Args:
        signal (torch.Tensor): The 1D audio signal tensor.
        sample_rate (int): The sampling rate of the audio (e.g., 16000).
        frame_size (float): Length of each frame in seconds.
        frame_stride (float): Step size between frames in seconds.
        
    Returns:
        torch.Tensor: A 2D tensor of shape (num_frames, frame_length).
    """
    frame_length = int(round(frame_size * sample_rate))
    frame_step = int(round(frame_stride * sample_rate))
    signal_length = signal.size(0)
    
    # Calculate number of frames and pad the signal to ensure no samples are dropped
    num_frames = int(math.ceil(float(abs(signal_length - frame_length)) / frame_step))
    pad_signal_length = num_frames * frame_step + frame_length
    pad_length = pad_signal_length - signal_length
    
    # Pad the tensor with zeros at the end
    pad_signal = F.pad(signal, (0, pad_length))
    
    # unfold(dimension, size, step) extracts sliding local blocks from a tensor
    frames = pad_signal.unfold(0, frame_length, frame_step)
    return frames


def apply_window(frames: torch.Tensor, window_type: str = 'hamming') -> torch.Tensor:
    """
    Applies a windowing function to the framed signal to minimize spectral leakage.
    
    Args:
        frames (torch.Tensor): The 2D tensor of framed audio.
        window_type (str): 'hamming', 'hanning', or 'rectangular'.
        
    Returns:
        torch.Tensor: The windowed frames.
    """
    frame_length = frames.size(1)
    
    # Create the time-step tensor, ensuring it lives on the same device as the frames
    n = torch.arange(frame_length, device=frames.device, dtype=frames.dtype)
    
    # Handcrafted window functions
    if window_type == 'hamming':
        window = 0.54 - 0.46 * torch.cos((2 * math.pi * n) / (frame_length - 1))
    elif window_type == 'hanning':
        window = 0.5 - 0.5 * torch.cos((2 * math.pi * n) / (frame_length - 1))
    elif window_type == 'rectangular':
        window = torch.ones(frame_length, device=frames.device, dtype=frames.dtype)
    else:
        raise ValueError("Unsupported window type. Choose 'hamming', 'hanning', or 'rectangular'.")
    
    # Broadcast the 1D window across the 2D frames tensor
    return frames * window
def compute_power_spectrum(frames: torch.Tensor, n_fft: int = 512) -> torch.Tensor:
    """
    Computes the power spectrum of the windowed frames using the real FFT.
    
    Args:
        frames (torch.Tensor): Windowed frames of shape (num_frames, frame_length).
        n_fft (int): The number of points for the FFT.
        
    Returns:
        torch.Tensor: Power spectrum of shape (num_frames, n_fft // 2 + 1).
    """
    # rfft computes the one-dimensional discrete Fourier Transform for real input
    mag_frames = torch.abs(torch.fft.rfft(frames, n=n_fft))
    
    # Power Spectrum formula: (|X(k)|^2) / N
    power_spectrum = (mag_frames ** 2) / n_fft
    return power_spectrum


def get_mel_filterbank(sample_rate: int, n_filters: int = 40, n_fft: int = 512, 
                       device: torch.device = torch.device('cpu')) -> torch.Tensor:
    """
    Creates a Mel-filterbank matrix from scratch.
    
    Args:
        sample_rate (int): Audio sampling rate.
        n_filters (int): Number of Mel bands.
        n_fft (int): FFT size.
        device (torch.device): The device to create the tensor on.
        
    Returns:
        torch.Tensor: Mel-filterbank matrix of shape (n_filters, n_fft // 2 + 1).
    """
    low_freq_mel = 0
    # Convert highest frequency (Nyquist) to Mel scale
    high_freq_mel = 2595 * torch.log10(1 + torch.tensor((sample_rate / 2) / 700.0, device=device))
    
    # Create linearly spaced points in the Mel scale
    mel_points = torch.linspace(low_freq_mel, high_freq_mel, n_filters + 2, device=device)
    
    # Convert Mel points back to Hertz
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    
    # Convert Hertz to FFT bin indices
    bins = torch.floor((n_fft + 1) * hz_points / sample_rate).to(torch.int32)
    
    # Build the triangular filters
    fbank = torch.zeros((n_filters, n_fft // 2 + 1), device=device)
    for m in range(1, n_filters + 1):
        f_m_minus = bins[m - 1].item()   # left
        f_m = bins[m].item()             # center
        f_m_plus = bins[m + 1].item()    # right

        # Up-slope
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1])
        # Down-slope
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m])
            
    return fbank


def dct_matrix(n_filters: int, num_ceps: int, device: torch.device = torch.device('cpu')) -> torch.Tensor:
    """
    Generates a Type-II Discrete Cosine Transform (DCT) matrix.
    
    Args:
        n_filters (int): Number of Mel filters (input size).
        num_ceps (int): Number of cepstral coefficients to keep (output size).
        device (torch.device): The device to create the tensor on.
        
    Returns:
        torch.Tensor: DCT matrix of shape (num_ceps, n_filters).
    """
    # Create basis matrices for k (cepstral index) and n (filter index)
    k = torch.arange(num_ceps, dtype=torch.float32, device=device).unsqueeze(1)
    n = torch.arange(n_filters, dtype=torch.float32, device=device).unsqueeze(0)
    
    # DCT-II formula
    matrix = torch.cos(math.pi * k * (2 * n + 1) / (2 * n_filters))
    
    # Orthogonal scaling
    matrix[0, :] *= math.sqrt(1.0 / n_filters)
    matrix[1:, :] *= math.sqrt(2.0 / n_filters)
    return matrix


def extract_mfcc(signal: torch.Tensor, sample_rate: int, num_ceps: int = 13, window_type: str = 'hamming') -> torch.Tensor:
    """
    The full manual pipeline tying all steps together.
    """
    device = signal.device
    
    # 1. Pre-emphasis
    emphasized_signal = pre_emphasis(signal)
    
    # 2. Framing & Windowing
    frames = frame_signal(emphasized_signal, sample_rate)
    windowed_frames = apply_window(frames, window_type)
    
    # 3. Power Spectrum (FFT)
    power_spectrum = compute_power_spectrum(windowed_frames, n_fft=512)
    
    # 4. Mel-Filterbank Application
    fbank = get_mel_filterbank(sample_rate, n_filters=40, n_fft=512, device=device)
    # Multiply power spectrum by the filterbank to get Mel energies
    mel_energies = torch.matmul(power_spectrum, fbank.T)
    
    # 5. Log-Compression (add epsilon to avoid log(0) errors)
    log_mel_energies = 10.0 * torch.log10(mel_energies + 1e-10)
    
    # 6. Discrete Cosine Transform (DCT)
    dct_mat = dct_matrix(n_filters=40, num_ceps=num_ceps, device=device)
    mfcc = torch.matmul(log_mel_energies, dct_mat.T)
    
    return mfcc
