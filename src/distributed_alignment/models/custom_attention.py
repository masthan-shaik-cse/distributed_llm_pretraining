import torch
import torch.nn as nn
import torch.nn.functional as F
from src.distributed_alignment.alignment.activation_steerer import ActivationSteerer
from src.distributed_alignment.interpretability.attention_analyzer import AttentionAnalyzer

class CustomAlignedAttention(nn.Module):
    """
    Enterprise-grade Memory-Efficient Attention mechanism embedded with
    Mechanistic Interpretability logs and Activation Steering hooks.
    """
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # --- Alignment Enhancements ---
        self.steerer = ActivationSteerer(hidden_dim=d_model)
        self.analyzer = AttentionAnalyzer(num_heads=n_heads)

    def forward(self, x: torch.Tensor, layer_idx: int = 0) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_probs = F.softmax(scores, dim=-1)
        
        # [MECHANISTIC INTERPRETABILITY] Log attention anomalies
        if not self.training:
            self.analyzer.log_diagnostics(layer_idx, attn_probs)
            
        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        out = self.out_proj(context)
        
        # [REPRESENTATION ENGINEERING] Apply forward hook for Activation Steering
        aligned_out = self.steerer(out)
        
        return aligned_out
