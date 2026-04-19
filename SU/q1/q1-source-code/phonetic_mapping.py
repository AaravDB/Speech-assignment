
import torch
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

def load_wav2vec2_model(model_id="facebook/wav2vec2-base-960h"):
    """
    Loads the pre-trained Hugging Face Wav2Vec2 model and processor.
    """
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id)
    return processor, model

def get_model_alignment(signal: torch.Tensor, sample_rate: int, processor, model) -> dict:
    """
    Uses Wav2Vec2 to get character-level predictions and maps them to Voiced/Unvoiced.
    """
    # Wav2Vec2 expects 1D arrays, not tensors with gradients
    input_values = processor(signal.numpy(), sampling_rate=sample_rate, return_tensors="pt").input_values
    
    # Run Inference
    with torch.no_grad():
        logits = model(input_values).logits
        
    # Get the predicted character IDs
    predicted_ids = torch.argmax(logits, dim=-1)[0]
    
    # Decode IDs back to actual letters/tokens
    tokens = processor.tokenizer.convert_ids_to_tokens(predicted_ids)
    
    # Wav2Vec2 frame stride is roughly 20ms (320 samples at 16kHz)
    w2v2_stride = 320 / sample_rate 
    
    # Phonetic Mapping Dictionary
    # Vowels and naturally voiced consonants
    voiced_chars = set(['A', 'E', 'I', 'O', 'U', 'Y', 'B', 'D', 'G', 'J', 'L', 'M', 'N', 'R', 'V', 'W', 'Z'])
    
    is_voiced_model = []
    
    for token in tokens:
        # Clean the token (Wav2Vec2 uses '|' for space and specific padding tokens)
        char = token.replace('|', '').replace('[PAD]', '')
        
        if char == '':
            is_voiced_model.append(0) # Silence/Unvoiced
        elif char in voiced_chars:
            is_voiced_model.append(1) # Voiced phonetic match
        else:
            is_voiced_model.append(0) # Unvoiced consonants (P, T, K, S, F, etc.)
            
    return {
        "is_voiced": is_voiced_model,
        "tokens": tokens,
        "frame_stride": w2v2_stride
    }

def extract_boundaries(is_voiced: list, frame_stride: float) -> list:
    """
    Converts a frame-by-frame binary mask into a list of timestamp boundaries (in seconds)
    where the signal transitions from unvoiced to voiced, or vice versa.
    """
    boundaries = []
    current_state = is_voiced[0]
    
    for i in range(1, len(is_voiced)):
        if is_voiced[i] != current_state:
            # Transition occurred
            time_in_seconds = i * frame_stride
            boundaries.append(time_in_seconds)
            current_state = is_voiced[i]
            
    return boundaries

def calculate_rmse(manual_boundaries: list, model_boundaries: list) -> float:
    """
    Calculates the Root Mean Square Error between the manual and model boundaries.
    Since the number of boundaries might differ slightly, we match each manual 
    boundary to the closest model boundary.
    """
    if len(manual_boundaries) == 0 or len(model_boundaries) == 0:
        return 0.0
        
    squared_errors = []
    
    for manual_b in manual_boundaries:
        # Find the nearest boundary predicted by Wav2Vec2
        closest_model_b = min(model_boundaries, key=lambda x: abs(x - manual_b))
        error = manual_b - closest_model_b
        squared_errors.append(error ** 2)
        
    # RMSE Math
    mse = np.mean(squared_errors)
    rmse = np.sqrt(mse)
    
    return rmse
