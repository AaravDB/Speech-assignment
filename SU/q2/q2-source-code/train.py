import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ---------------------------------------------------------
# 1. THE DISENTANGLER AUTO-ENCODER (Nam et al., 2024)
# ---------------------------------------------------------
class Disentangler(nn.Module):
    def __init__(self, input_dim=192, latent_dim=128):
        super(Disentangler, self).__init__()
        # The input is a 192-D embedding from a frozen speaker model (like ECAPA-TDNN)
        
        # Encoder: Compresses the 192-D entangled vector into 128-D
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )
        
        # Decoder: Reconstructs the 192-D vector from the 128-D latent space
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )
        
    def forward(self, x):
        latent = self.encoder(x)
        
        # SPLIT THE LATENT SPACE IN HALF
        # First half is the Speaker Vector (z_s), Second half is Environment Vector (z_e)
        z_s, z_e = torch.chunk(latent, 2, dim=1) 
        
        reconstructed = self.decoder(latent)
        return reconstructed, z_s, z_e

    def decode_swapped(self, z_s, z_e):
        # Recombine a swapped z_s and z_e and decode
        latent = torch.cat([z_s, z_e], dim=1)
        return self.decoder(latent)

# ---------------------------------------------------------
# 2. REDUCED REPRODUCTION: SYNTHETIC DATALOADER
# ---------------------------------------------------------
def generate_synthetic_batch(batch_size=32, embed_dim=192):
    """
    Simulates embeddings from a frozen model to save Kaggle GPU time.
    Generates pairs: Same speaker, but one is 'clean' and one is 'noisy'.
    """
    # Create random base speaker identities
    base_speaker = torch.randn(batch_size, embed_dim) 
    
    # Create environmental noise vectors
    clean_env = torch.randn(batch_size, embed_dim) * 0.1
    noisy_env = torch.randn(batch_size, embed_dim) * 0.8
    
    # Entangle them (This is what a standard model outputs)
    embed_clean = base_speaker + clean_env
    embed_noisy = base_speaker + noisy_env
    
    return embed_clean, embed_noisy

# ---------------------------------------------------------
# 3. TRAINING LOOP WITH THE "SWAPPING TRICK"
# ---------------------------------------------------------
def train_model():
    print("Initializing Disentangler Auto-encoder...")
    model = Disentangler(input_dim=192, latent_dim=128)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss() # Reconstruction loss
    
    epochs = 50
    batch_size = 64
    
    print("Starting Training (Baseline Implementation)...")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # 1. Get paired data (same speaker, different environments)
        emb_clean, emb_noisy = generate_synthetic_batch(batch_size)
        
        # 2. Forward pass for both
        recon_clean, zs_clean, ze_clean = model(emb_clean)
        recon_noisy, zs_noisy, ze_noisy = model(emb_noisy)
        
        # 3. Base Reconstruction Loss (Ensure we don't lose data)
        loss_recon = criterion(recon_clean, emb_clean) + criterion(recon_noisy, emb_noisy)
        
        # 4. THE SWAPPING TRICK (Nam et al.)
        # Swap the environments: Put the clean environment on the noisy speaker vector
        swapped_clean = model.decode_swapped(zs_noisy, ze_clean)
        swapped_noisy = model.decode_swapped(zs_clean, ze_noisy)
        
        # The decoder should still accurately reconstruct the respective target embeddings!
        loss_swap = criterion(swapped_clean, emb_clean) + criterion(swapped_noisy, emb_noisy)
        
        # Total loss
        loss = loss_recon + (0.5 * loss_swap)
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Recon Loss: {loss_recon.item():.4f} | Swap Loss: {loss_swap.item():.4f}")

    # Save the baseline checkpoint
    torch.save(model.state_dict(), '/kaggle/working/q2/results/baseline_disentangler.pth')
    print("Training complete! Model saved to q2/results/baseline_disentangler.pth")

if __name__ == "__main__":
    train_model()
