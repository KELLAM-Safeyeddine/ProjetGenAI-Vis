"""Petit CNN, discriminateur et diffusion conditionnée par l'image bicubique."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x):
        return x + self.layers(x) * 0.1


class SmallCNN(nn.Module):
    def __init__(self, scale=2, channels=32, blocks=4):
        super().__init__()
        self.scale = scale
        self.layers = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(),
                                    *[Residual(channels) for _ in range(blocks)],
                                    nn.Conv2d(channels, 3 * scale * scale, 3, padding=1),
                                    nn.PixelShuffle(scale))

    def forward(self, lr):
        base = F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + self.layers(lr)


class Discriminator(nn.Module):
    def __init__(self, channels=24):
        super().__init__()
        layers, previous = [], 3
        for width in (channels, channels * 2, channels * 4):
            layers.extend([nn.Conv2d(previous, width, 3, stride=2, padding=1), nn.LeakyReLU(0.2)])
            previous = width
        self.layers = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(previous, 1))

    def forward(self, hr):
        return self.layers(hr)


class Denoiser(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(32, channels), nn.SiLU(), nn.Linear(channels, channels))
        self.first = nn.Conv2d(6, channels, 3, padding=1)
        self.down = nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1)
        self.body = nn.Sequential(Residual(channels * 2), Residual(channels * 2))
        self.last = nn.Sequential(nn.Conv2d(channels * 3, channels, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(channels, 3, 3, padding=1))

    def forward(self, noisy, condition, steps):
        frequency = torch.exp(-math.log(10000) * torch.arange(16, device=steps.device) / 15)
        angles = steps.float()[:, None] * frequency[None]
        embedding = self.time(torch.cat([angles.sin(), angles.cos()], dim=1))
        skip = F.silu(self.first(torch.cat([noisy, condition], dim=1)) + embedding[:, :, None, None])
        lower = self.body(F.silu(self.down(skip)))
        lower = F.interpolate(lower, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.last(torch.cat([skip, lower], dim=1))


class LightDiffusion(nn.Module):
    def __init__(self, scale=2, channels=32, timesteps=200):
        super().__init__()
        self.scale, self.timesteps = scale, timesteps
        self.denoiser = Denoiser(channels)
        # Calendrier cosinus : le dernier état est proche d'un bruit gaussien.
        t = torch.linspace(0, timesteps, timesteps + 1)
        curve = torch.cos(((t / timesteps + 0.008) / 1.008) * math.pi / 2).square()
        betas = (1 - curve[1:] / curve[:-1]).clamp(0.0001, 0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1 - betas, dim=0))

    def condition(self, lr):
        return F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False).clamp(0, 1)

    def loss(self, lr, hr):
        condition = self.condition(lr) * 2 - 1
        residual = hr * 2 - 1 - condition
        steps = torch.randint(self.timesteps, (hr.shape[0],), device=hr.device)
        alpha = self.alpha_bar[steps, None, None, None]
        noise = torch.randn_like(residual)
        noisy = alpha.sqrt() * residual + (1 - alpha).sqrt() * noise
        return F.mse_loss(self.denoiser(noisy, condition, steps), noise)

    @torch.no_grad()
    def sample(self, lr, sampling_steps=20, generator=None):
        if not 1 <= sampling_steps <= self.timesteps:
            raise ValueError("Nombre d'étapes d'échantillonnage invalide.")
        condition = self.condition(lr) * 2 - 1
        noisy = torch.randn(condition.shape, device=lr.device, generator=generator)
        schedule = torch.linspace(self.timesteps - 1, 0, sampling_steps, device=lr.device).long()
        # DDIM déterministe (eta=0), conditionné par la même LR à chaque étape.
        for index, step in enumerate(schedule):
            batch_steps = step.expand(lr.shape[0])
            alpha = self.alpha_bar[step]
            prediction = self.denoiser(noisy, condition, batch_steps)
            clean = ((noisy - (1 - alpha).sqrt() * prediction) / alpha.sqrt()).clamp(-2, 2)
            if index + 1 == len(schedule):
                noisy = clean
            else:
                previous = self.alpha_bar[schedule[index + 1]]
                noisy = previous.sqrt() * clean + (1 - previous).sqrt() * prediction
        return ((noisy + condition + 1) / 2).clamp(0, 1)


def build(config):
    if config["method"] == "diffusion":
        return LightDiffusion(config["scale"], config["channels"], config["timesteps"])
    if config["method"] in ("cnn", "gan"):
        return SmallCNN(config["scale"], config["channels"], config["blocks"])
    raise ValueError("La référence bicubique n'a pas de poids à entraîner.")
