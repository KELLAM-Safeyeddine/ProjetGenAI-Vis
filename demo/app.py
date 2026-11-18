"""Démo : image LR, méthode et comparaison avec le même zoom."""
import argparse

import gradio as gr
import torch
from PIL import Image, ImageOps

from src.donnees import image, tensor
from src.inference import ROOT, load, predict, read_config, setup


def restore(source, method, zoom, x, y):
    if source is None:
        raise gr.Error("Charger une petite image avant de lancer la comparaison.")
    source = ImageOps.exif_transpose(source).convert("RGB")
    if max(source.size) > 512 or min(source.size) < 8:
        raise gr.Error("Choisir une image de 8 à 512 pixels par côté.")
    config = read_config(ROOT / "configs" / f"{method}.yaml")
    device = setup(config["seed"])
    try:
        model, _ = load(config, device)
    except (FileNotFoundError, ValueError) as error:
        raise gr.Error(str(error)) from error
    lr = tensor(source)[None].to(device)
    with torch.inference_mode():
        restored = image(predict(model, lr, config)[0])
        base = dict(config, method="bicubique")
        bicubic = image(predict(None, lr, base)[0])
    # Le modèle est relâché entre deux demandes pour éviter de cumuler la VRAM.
    del model, lr
    if device.type == "cuda":
        torch.cuda.empty_cache()
    width, height = restored.size
    crop_width, crop_height = max(1, round(width / zoom)), max(1, round(height / zoom))
    left, top = round(float(x) * (width - crop_width)), round(float(y) * (height - crop_height))
    box = (left, top, left + crop_width, top + crop_height)
    display_size = (max(1, round(384 * crop_width / max(crop_width, crop_height))),
                    max(1, round(384 * crop_height / max(crop_width, crop_height))))
    return (bicubic, restored,
            bicubic.crop(box).resize(display_size, Image.Resampling.NEAREST),
            restored.crop(box).resize(display_size, Image.Resampling.NEAREST))


def build_app():
    with gr.Blocks(title="Super-résolution à faible coût", analytics_enabled=False) as app:
        gr.Markdown("# Super-résolution à faible coût\nComparer un agrandissement bicubique et une méthode, puis examiner la même zone.")
        with gr.Row():
            source = gr.Image(type="pil", sources=["upload"], label="Petite image (8 à 512 pixels par côté)")
            method = gr.Dropdown(["bicubique", "cnn", "gan", "diffusion"], value="bicubique", label="Méthode")
        with gr.Row():
            zoom = gr.Slider(1, 8, value=4, step=1, label="Zoom")
            x = gr.Slider(0, 1, value=0.5, label="Position horizontale")
            y = gr.Slider(0, 1, value=0.5, label="Position verticale")
        run = gr.Button("Comparer")
        with gr.Row():
            baseline = gr.Image(label="Bicubique", interactive=False)
            restored = gr.Image(label="Méthode choisie", interactive=False)
        with gr.Row():
            baseline_zoom = gr.Image(label="Bicubique : zoom", interactive=False)
            restored_zoom = gr.Image(label="Méthode choisie : zoom", interactive=False)
        run.click(restore, [source, method, zoom, x, y],
                  [baseline, restored, baseline_zoom, restored_zoom], concurrency_limit=1)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Créer un lien Gradio temporaire, utile sur Colab.")
    args = parser.parse_args()
    build_app().launch(share=args.share, server_name="127.0.0.1")
