import torch
import torch.nn as nn

class ActivationSteerer(nn.Module):
    """
    Representation Engineering Module.
    Injects a mathematical "steering vector" directly into the residual stream 
    of the Transformer blocks during the forward pass. This forces the model 
    towards aligned (e.g., honest, safe) latent representations.
    """
    def __init__(self, hidden_dim: int, steering_intensity: float = 1.5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.steering_intensity = steering_intensity
        # In a real scenario, this vector is derived by subtracting the mean activations
        # of "sycophantic" prompts from "honest" prompts.
        self.register_buffer('steering_vector', torch.randn(hidden_dim) * 0.01)
        self.active = True

    def update_steering_vector(self, new_vector: torch.Tensor):
        """ Updates the steering direction dynamically during pre-training. """
        assert new_vector.shape == (self.hidden_dim,)
        self.steering_vector.copy_(new_vector)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward hook logic. Modifies the residual stream in-place.
        """
        if self.active and self.training:
            # Apply the steering vector scaled by intensity
            steered_states = hidden_states + (self.steering_vector * self.steering_intensity)
            return steered_states
        return hidden_states

    def toggle_steering(self, state: bool):
        self.active = state
