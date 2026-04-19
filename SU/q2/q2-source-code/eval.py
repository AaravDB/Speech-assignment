import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import sys
import os

# Add q2 to path so we can import our baseline model and data generator
sys.path.append('/kaggle/working/q2')
from train import Disentangler, generate_synthetic_batch

# ---------------------------------------------------------
# 1. DELIVERABLE D: THE IMPROVED MODEL TRAINING
# ---------------------------------------------------------
def train_improved_model():
    print("\n--- Training IMPROVED Disentangler (Orthogonality + Consistency) ---")
    model = Disentangler(input_dim=192, latent_dim=128)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    cos_sim = nn.CosineSimilarity(dim=1)
    
    epochs = 50
    batch_size = 64
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        emb_clean, emb_noisy = generate_synthetic_batch(batch_size)
        recon_clean, zs_clean, ze_clean = model(emb_clean)
        recon_noisy, zs_noisy, ze_noisy = model(emb_noisy)
        
        # 1. Base Loss: Don't lose data
        loss_recon = criterion(recon_clean, emb_clean) + criterion(recon_noisy, emb_noisy)
        
        # 2. OUR IMPROVEMENT A (Orthogonality): Voice and Noise should share 0 info
        loss_ortho = torch.mean(torch.abs(cos_sim(zs_clean, ze_clean))) + \
                     torch.mean(torch.abs(cos_sim(zs_noisy, ze_noisy)))
        
        # 3. OUR IMPROVEMENT B (Consistency): Voice vector should be identical regardless of noise
        loss_consistency = 1.0 - torch.mean(cos_sim(zs_clean, zs_noisy))
        
        # Total loss heavily penalizes entanglement
        loss = loss_recon + (0.5 * loss_ortho) + (1.0 * loss_consistency)
        
        loss.backward()
        optimizer.step()
        
    torch.save(model.state_dict(), '/kaggle/working/q2/results/improved_disentangler.pth')
    print("-> Improved model saved to q2/results/improved_disentangler.pth")
    return model

# ---------------------------------------------------------
# 2. DELIVERABLE C & D: EVALUATION & COMPARISON
# ---------------------------------------------------------
def evaluate_models():
    print("\n--- Evaluating Models ---")
    
    # 1. Load Baseline (Make sure you ran train.py first!)
    baseline = Disentangler()
    baseline.load_state_dict(torch.load('/kaggle/working/q2/results/baseline_disentangler.pth'))
    baseline.eval()
    
    # 2. Train and Load Improved
    improved = train_improved_model()
    improved.eval()
    
    # 3. Generate a massive test set (500 pairs)
    emb_clean, emb_noisy = generate_synthetic_batch(500)
    
    # 4. Extract Speaker Vectors
    with torch.no_grad():
        _, zs_clean_base, _ = baseline(emb_clean)
        _, zs_noisy_base, _ = baseline(emb_noisy)
        
        _, zs_clean_imp, _ = improved(emb_clean)
        _, zs_noisy_imp, _ = improved(emb_noisy)
        
    cos_sim = nn.CosineSimilarity(dim=1)
    
    # Metric 1: Raw ECAPA-TDNN (No Auto-encoder applied)
    sim_raw = cos_sim(emb_clean, emb_noisy).mean().item()
    
    # Metric 2: Baseline (Nam et al.)
    sim_base = cos_sim(zs_clean_base, zs_noisy_base).mean().item()
    
    # Metric 3: Improved (Ours)
    sim_imp = cos_sim(zs_clean_imp, zs_noisy_imp).mean().item()
    
    print(f"\nRESULTS (Speaker Vector Robustness to Noise):")
    print(f"1. Raw Entangled Embeddings Similarity: {sim_raw:.4f}")
    print(f"2. Baseline Disentangler (Paper) Similarity: {sim_base:.4f}")
    print(f"3. Improved Disentangler (Ours) Similarity: {sim_imp:.4f}")
    
    # ---------------------------------------------------------
    # 3. VISUALIZATION
    # ---------------------------------------------------------
    labels = ['Raw Entangled', 'Baseline (Paper)', 'Improved (Ours)']
    scores = [sim_raw, sim_base, sim_imp]
    
    plt.figure(figsize=(9, 6))
    bars = plt.bar(labels, scores, color=['#ff9999','#66b3ff','#99ff99'], edgecolor='black')
    plt.ylim(0, 1.1)
    plt.ylabel('Cosine Similarity (Higher is Better)')
    plt.title('Speaker Vector Robustness in Mismatched Environments')
    
    # Add data labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.4f}", ha='center', va='bottom', fontweight='bold')
        
    os.makedirs('/kaggle/working/q2/results', exist_ok=True)
    save_path = '/kaggle/working/q2/results/improvement_comparison.png'
    plt.savefig(save_path, dpi=300)
    print(f"\n-> Saved comparison plot to {save_path}")

if __name__ == "__main__":
    evaluate_models()
