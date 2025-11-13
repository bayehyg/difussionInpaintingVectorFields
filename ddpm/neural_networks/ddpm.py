import math
import numpy as np
import torch
import torch.nn as nn

from data_prep.data_initializer import DDInitializer
from noising_process.incompressible_gp.adding_noise.divergence_free_noise import layered_div_free_noise

dd = DDInitializer()
def cosine_beta_schedule(n_steps, s=0.008):
        steps = torch.arange(n_steps + 1, dtype=torch.float64)
        f_t = torch.cos(((steps / n_steps) + s) / (1 + s) * math.pi / 2) ** 2
        alphas_cumprod = f_t / f_t[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(0.0001, 0.9999).float()

class GaussianDDPM(nn.Module):  
    def __init__(self, network, n_steps=200, min_beta=10 ** -4, max_beta=0.02, device=None, image_chw=(1, 64, 128)):
        super(GaussianDDPM, self).__init__()
        self.n_steps = n_steps
        self.device = device
        # The shape of input images
        self.image_chw = image_chw
        self.network = network.to(device)

        # Linearly spaced tensor of betas (the variance of the 
        # Gaussian noise added) from min_beta to max_beta
        self.betas = cosine_beta_schedule(n_steps).to(device)

        # Useful variable for making noise-adding more tractable (see og paper)
        self.alphas = 1 - self.betas

        # Cumulative products of alphas (alpha_bars) to determine to how much of
        # the noise needs to be removed to progressively denoise the image.
        self.alpha_bars = torch.tensor([torch.prod(self.alphas[:i + 1]) for i in range(len(self.alphas))]).to(device)

    def generate_divergence_free_noise(self, shape, device):
        """Generate divergence-free noise for hybrid noise schedule"""
        batch, channels, height, width = shape
        assert channels == 2, "Divergence-free noise expects 2 channels (u, v)"
        return layered_div_free_noise(batch, height, width, device=device)

    def compute_hybrid_weight(self, t, schedule_type="cosine"):
        """
        Compute the weighting factor w_t for blending Gaussian and divergence-free noise.

        Args:
            t: Current timestep (int or tensor)
            schedule_type: Type of weighting schedule ('cosine', 'linear', 'sigmoid')
        Returns:
            w_t: Weight factor between 0 and 1
        """
        if isinstance(t, int):
            t = torch.tensor(t, dtype=torch.float32, device=self.device)
        elif isinstance(t, torch.Tensor):
            t = t.float().to(self.device)

        # Normalize t to [0, 1] range
        t_normalized = t / self.n_steps

        if schedule_type == "cosine":
            # Cosine weighting: starts at 0 (pure Gaussian) and goes to 1 (pure divergence-free)
            w_t = 0.5 * (1 - torch.cos(np.pi * t_normalized))
        elif schedule_type == "linear":
            # Linear weighting: w_t = t/T
            w_t = t_normalized
        elif schedule_type == "sigmoid":
            # Sigmoid weighting: w_t = sigmoid(a * (t/T - 0.5)) with a=6 for smooth transition
            a = 6.0
            w_t = torch.sigmoid(a * (t_normalized - 0.5))
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")

        return w_t



    def forward(self, x0, t, epsilon=None, one_step=False):
        # Extract the shape of the input images
        n, c, h, w = x0.shape

        if one_step:
            a_bar = self.alphas[t]
        else:
            # Get the cumulative product of alphas for the given timestep t
            a_bar = self.alpha_bars[t]

        # If epsilon (noise) is not provided, generate noise
        if epsilon is None:
            # Check if hybrid noise is enabled in config
            use_hybrid_noise = dd.get_attribute('use_hybrid_noise')

            if use_hybrid_noise and c == 2:  # Only apply hybrid noise for vector fields (2 channels)
                # Get the weighting schedule type from config
                schedule_type = dd.get_attribute('hybrid_weight_schedule')

                # Compute hybrid weighting factor
                w_t = self.compute_hybrid_weight(t, schedule_type)

                # Generate both types of noise
                eps_gauss = torch.randn(n, c, h, w).to(self.device)
                eps_divfree = self.generate_divergence_free_noise((n, c, h, w), self.device)

                # Handle different timestep shapes for batched operations
                if isinstance(w_t, torch.Tensor) and w_t.numel() > 1:
                    # Reshape w_t for broadcasting: (batch_size, 1, 1, 1)
                    w_t = w_t.reshape(n, 1, 1, 1)

                # Blend the noises: ε_t = (1 - w_t) * ε_gauss + w_t * ε_divfree
                epsilon = (1 - w_t) * eps_gauss + w_t * eps_divfree
            else:
                # Fallback to regular Gaussian noise
                epsilon = torch.randn(n, c, h, w).to(self.device)

        # Add noise to the image:
        # - Scale the original image by sqrt(a_bar)
        # - Scale the noise by sqrt(1 - a_bar)
        # - Combine the scaled original image and scaled noise to get the noisy image
        if dd.get_noise_strategy().get_gaussian_scaling():
            noisy = a_bar.sqrt().reshape(n, 1, 1, 1) * x0 + (1 - a_bar).sqrt().reshape(n, 1, 1, 1) * epsilon
        else:
            noisy = a_bar.sqrt().reshape(n, 1, 1, 1) * x0 + epsilon

        # Return the noisy image
        return noisy

    def backward(self, x, t):
        # Run each image through the network for each timestep t in the vector t.
        # The network returns its estimation of the noise that was added.
        return self.network(x, t)
