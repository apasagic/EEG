import torch
import torch.nn.functional as F

def info_nce_loss(z1, z2, temperature=0.1):
    """
    Calculate the InfoNCE loss for contrastive learning.
    
    DATA FLOW EXPLANATION:
    ----------------------
    Input batch: x [B, C, T] where B=batch_size, C=channels, T=time_samples
    
    1. Same batch x gets two different augmentations:
       - aug1(x) -> feature_extractor -> contrastive_head -> z1 [B, D]
       - aug2(x) -> feature_extractor -> contrastive_head -> z2 [B, D]
    
    2. POSITIVE PAIRS: z1[i] ↔ z2[i] (same original sample, different augmentations)
       - We want these to be similar (high cosine similarity)
    
    3. NEGATIVE PAIRS: z1[i] ↔ z2[j] where i≠j (different original samples)
       - We want these to be dissimilar (low cosine similarity)
       - Also includes z1[i] ↔ z1[j] and z2[i] ↔ z2[j] where i≠j

    Parameters
    ----------
    z1 : torch.Tensor
        Embeddings of the first set of augmented views (B, D).
    z2 : torch.Tensor
        Embeddings of the second set of augmented views (B, D).
    temperature : float, optional
        Temperature parameter for scaling the logits.

    Returns
    -------
    torch.Tensor
        The InfoNCE loss.
    """
    batch_size = z1.shape[0]
    
    # Concatenate all embeddings: [z1; z2] -> shape [2B, D]
    z = torch.cat([z1, z2], dim=0)
    
    # Compute similarity matrix between ALL pairs: [2B, 2B]
    # This includes z1↔z1, z1↔z2, z2↔z1, z2↔z2 similarities
    sim = torch.matmul(z, z.T) / temperature
    
    # Create mask to remove self-similarities (diagonal elements)
    # We don't want z[i] to be compared with itself
    logits_mask = (~torch.eye(2 * batch_size, dtype=torch.bool)).to(z.device)
    
    # POSITIVE PAIRS: similarity between z1[i] and z2[i] (same original sample)
    pos_sim = (z1 * z2).sum(dim=-1) / temperature  # Element-wise mult + sum = dot product
    pos = torch.exp(pos_sim)
    # Duplicate for both z1->z2 and z2->z1 directions: [2B]
    pos = torch.cat([pos, pos], dim=0)
    
    # NEGATIVE PAIRS: sum of similarities with ALL other samples (masked)
    # This includes all i≠j pairs across the full [2B, 2B] similarity matrix
    denom = (torch.exp(sim) * logits_mask).sum(dim=1)
    
    # InfoNCE loss: -log(positive_similarity / sum_all_negative_similarities)
    loss = -torch.log(pos / denom)
    return loss.mean()

def combined_loss(contrastive_output, reconstruction_output, original_input, mask, contrastive_weight=1.0, reconstruction_weight=1.0, temperature=0.1):
    """
    Calculate a combined loss for contrastive and reconstruction tasks.

    Parameters
    ----------
    contrastive_output : tuple
        A tuple containing the two sets of augmented embeddings (z1, z2).
    reconstruction_output : torch.Tensor
        The reconstructed EEG signal.
    original_input : torch.Tensor
        The original, unmasked EEG signal.
    mask : torch.Tensor
        The boolean mask used for reconstruction.
    contrastive_weight : float, optional
        The weight for the contrastive loss.
    reconstruction_weight : float, optional
        The weight for the reconstruction loss.
    temperature : float, optional
        The temperature for the InfoNCE loss.

    Returns
    -------
    torch.Tensor
        The combined loss.
    """
    z1, z2 = contrastive_output
    
    # Contrastive loss
    contrastive_loss = info_nce_loss(z1, z2, temperature)
    
    # Reconstruction loss (MSE on masked positions)
    mask_expanded = mask.unsqueeze(1).float()
    reconstruction_loss = F.mse_loss(reconstruction_output * mask_expanded, original_input * mask_expanded, reduction='sum') / mask_expanded.sum()
    
    # Combined loss
    total_loss = (contrastive_weight * contrastive_loss) + (reconstruction_weight * reconstruction_loss)
    
    return total_loss