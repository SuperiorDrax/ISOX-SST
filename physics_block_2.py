import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torchdiffeq import odeint

class PhysicsODEFunc(nn.Module):
    """
    Physics-informed ODE function that incorporates simplified atmospheric dynamics.
    Modified for improved numerical stability.
    """

    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.embed_dim = embed_dim

        # Neural network to learn corrections to physics-based derivatives
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim)
        )

        # Physical parameters (learnable) - with smaller initial values for stability
        self.diffusion = nn.Parameter(torch.ones(1, 1, embed_dim) * 0.001)  # Reduced from 0.01
        self.advection = nn.Parameter(torch.ones(1, 1, embed_dim) * 0.01)   # Reduced from 0.1
        self.forcing = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Scaling factor to control gradient magnitude
        self.scale_factor = nn.Parameter(torch.tensor(0.1))

    def forward(self, t, x):
        """ODE function dx/dt = f(t, x) with improved numerical stability"""
        # Use padding that maintains the shape
        padded = F.pad(x, (0, 0, 1, 1), mode='constant', value=0.0)

        # Compute diffusion term (simple Laplacian)
        diffusion_term = self.diffusion * (padded[:, 2:, :] + padded[:, :-2, :] - 2 * x)

        # Compute advection term
        advection_term = self.advection * (padded[:, 2:, :] - padded[:, :-2, :]) / 2

        # Basic physics
        physics_term = diffusion_term + advection_term + self.forcing

        # Neural network correction
        correction = self.net(x)

        # Combine physics and learned dynamics with scaling
        combined = physics_term + self.scale_factor * correction
        
        # Apply gradient clipping to prevent numerical instability
        return torch.tanh(combined) * 0.5  # Scale to moderate rate of change

class PhysicsODEBlock(nn.Module):
    """
    ODE block that evolves the latent representation through time
    using physics-informed dynamics with improved numerical stability.
    """

    def __init__(self, odefunc, integration_time=1.0):
        super().__init__()
        self.odefunc = odefunc
        self.integration_time = integration_time

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, H, D]
        Returns:
            Evolved tensor of shape [B, H, D]
        """
        # Define integration time points
        integration_time = torch.tensor([0, self.integration_time]).float().to(x.device)

        # First try with euler method (fixed step size)
        out = odeint(
            self.odefunc, 
            x, 
            integration_time, 
            method='euler',
            options={'step_size': 0.1}  # Use a larger fixed step size
        )
        return out[1]  # Return final state

class BidirectionalPhysicsBlock(nn.Module):
    def __init__(self, data_size, hidden_dim, integration_time=1.0):
        super().__init__()
        self.data_size = data_size
        self.hidden_dim = hidden_dim

        self.lat_ode_func = PhysicsODEFunc(hidden_dim, hidden_dim * 2)
        self.lon_ode_func = PhysicsODEFunc(hidden_dim, hidden_dim * 2)

        self.lat_ode = PhysicsODEBlock(self.lat_ode_func, integration_time=integration_time)
        self.lon_ode = PhysicsODEBlock(self.lon_ode_func, integration_time=integration_time)
        self.compress = nn.Linear(hidden_dim * 3, hidden_dim)

        # Mainly use the original data
        nn.init.zeros_(self.compress.weight)
        nn.init.zeros_(self.compress.bias)

    def forward(self, x):
        skip = x
        H, W = self.data_size
        # Incoming [B, H, W, D] -> [B, H, D] + [B, W, D]
        x = x.reshape([x.shape[0], *self.data_size, x.shape[-1]])
        x1, x2 = x.mean(axis=2), x.mean(axis=1)
        x1, x2 = self.lat_ode(x1), self.lon_ode(x2)

        x1 = x1.unsqueeze(2).expand(-1, -1, W, -1)
        x2 = x2.unsqueeze(1).expand(-1, H, -1, -1)
        x = torch.cat([x, x1, x2], dim=-1)
        x = self.compress(x) # Hidden dim back to D

        return skip + x