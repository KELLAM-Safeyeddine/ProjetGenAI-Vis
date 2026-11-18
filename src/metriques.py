"""Métriques RGB [0,1], même retrait de bord pour les trois mesures."""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


class Metrics:
    def __init__(self):
        import lpips
        # Calcul CPU, séparé du chronométrage et des mesures VRAM d'inférence.
        self.perceptual = lpips.LPIPS(net="alex", verbose=False).cpu().eval()

    @torch.inference_mode()
    def __call__(self, prediction, target, border):
        prediction = prediction.detach().cpu().float().clamp(0, 1)
        target = target.detach().cpu().float().clamp(0, 1)
        if prediction.shape != target.shape:
            raise ValueError("Les dimensions de la prédiction et de la référence diffèrent.")
        prediction = prediction[:, border:-border, border:-border]
        target = target[:, border:-border, border:-border]
        a, b = prediction.permute(1, 2, 0).numpy(), target.permute(1, 2, 0).numpy()
        if min(a.shape[:2]) < 64:
            raise ValueError("Au moins 64 pixels par côté après retrait du bord pour LPIPS.")
        mse = np.mean((a - b) ** 2)
        psnr = float("inf") if mse == 0 else float(peak_signal_noise_ratio(b, a, data_range=1))
        ssim = float(structural_similarity(b, a, channel_axis=2, data_range=1,
                                          gaussian_weights=True, sigma=1.5,
                                          use_sample_covariance=False, win_size=11))
        perceptual = self.perceptual(prediction[None] * 2 - 1, target[None] * 2 - 1)
        return {"psnr_db": psnr, "ssim": ssim, "lpips": float(perceptual.item())}
