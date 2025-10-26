import torch
import torch.nn.functional as F

def info_nce_loss(z1, z2, temperature=0.1):
    """
    Calculate the InfoNCE loss for contrastive learning.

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
    z = torch.cat([z1, z2], dim=0)
    sim = torch.matmul(z, z.T) / temperature
    
    # Create a mask to remove self-similarities
    logits_mask = (~torch.eye(2 * batch_size, dtype=torch.bool)).to(z.device)
    
    # Numerator: similarity between positive pairs
    pos = torch.exp((z1 * z2).sum(dim=-1) / temperature)
    pos = torch.cat([pos, pos], dim=0)
    
    # Denominator: sum of similarities with all other samples
    denom = (torch.exp(sim) * logits_mask).sum(dim=1)
    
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