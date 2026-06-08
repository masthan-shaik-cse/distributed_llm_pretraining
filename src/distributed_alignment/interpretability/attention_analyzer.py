import torch
import torch.nn.functional as F

class AttentionAnalyzer:
    """
    Mechanistic Interpretability Diagnostic Node.
    Monitors the entropy of attention heads across the distributed cluster
    to detect the formation of induction heads or deceptive alignment circuits.
    """
    def __init__(self, num_heads: int):
        self.num_heads = num_heads

    def compute_head_entropy(self, attention_probs: torch.Tensor) -> torch.Tensor:
        """
        Calculates the Shannon entropy of the attention distribution.
        Low entropy indicates a "sharp" focus (potential induction head).
        """
        # attention_probs shape: (batch, heads, seq_len, seq_len)
        # Add epsilon to prevent log(0)
        entropy = -torch.sum(attention_probs * torch.log(attention_probs + 1e-9), dim=-1)
        # Average across sequence and batch to get per-head entropy
        mean_entropy = entropy.mean(dim=(0, 2))
        return mean_entropy

    def log_diagnostics(self, layer_idx: int, attention_probs: torch.Tensor):
        """
        Logs structural anomalies to the interpretability audit trail.
        """
        entropies = self.compute_head_entropy(attention_probs)
        for head_idx, entropy in enumerate(entropies):
            if entropy < 0.5:
                # Highly concentrated attention detected
                print(f"[Mechanistic Warning] Layer {layer_idx}, Head {head_idx} exhibits unusually low entropy ({entropy:.2f}). Potential induction circuit forming.")
