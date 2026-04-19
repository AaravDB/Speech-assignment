import torch
import torch.nn as nn

class FairCTCLoss(nn.Module):
    def __init__(self, blank_id=0, lambda_fairness=0.5):
        super().__init__()
        self.ctc = nn.CTCLoss(blank=blank_id, reduction='none') 
        self.lambda_fairness = lambda_fairness

    def forward(self, log_probs, targets, input_lengths, target_lengths, demographic_labels):
        batch_losses = self.ctc(log_probs, targets, input_lengths, target_lengths)
        
        male_losses = batch_losses[demographic_labels == 0]
        female_losses = batch_losses[demographic_labels == 1]
        
        mean_loss = batch_losses.mean()
        
        if len(male_losses) > 0 and len(female_losses) > 0:
            fairness_penalty = torch.abs(male_losses.mean() - female_losses.mean())
        else:
            fairness_penalty = 0.0 
            
        return mean_loss + (self.lambda_fairness * fairness_penalty)
