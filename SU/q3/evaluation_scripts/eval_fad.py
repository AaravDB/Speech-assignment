from frechet_audio_distance import FrechetAudioDistance

def run_evaluation():
    frechet = FrechetAudioDistance(
        model_name="vggish",
        sample_rate=16000,
        use_pca=False, 
        use_activation=False,
        verbose=False
    )

    fad_score = frechet.score("/kaggle/working/q3/examples/original", 
                              "/kaggle/working/q3/examples/obfuscated", 
                              dtype="float32")
    
    print(f"Fréchet Audio Distance (FAD): {fad_score:.4f}")

if __name__ == "__main__":
    run_evaluation()
