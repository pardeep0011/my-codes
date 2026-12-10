"""Run neural style transfer with a pretrained VGG19 feature extractor.

Example:
    python neural_style_transfer.py content.jpg style.jpg --output stylized.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from PIL import Image
from torchvision import models, transforms

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def load_image(image_path, max_size=512, shape=None):
    image = Image.open(image_path).convert("RGB")
    resize = shape if shape is not None else max_size
    pipeline = transforms.Compose([
        transforms.Resize(resize),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return pipeline(image).unsqueeze(0).to(DEVICE)


def im_convert(tensor):
    image = tensor.detach().cpu().squeeze(0).clone()
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    image = (image * std + mean).clamp(0, 1)
    return transforms.ToPILImage()(image)


def get_features(image, model, layers=None):
    if layers is None:
        layers = {
            "0": "conv1_1",
            "5": "conv2_1",
            "10": "conv3_1",
            "19": "conv4_1",
            "21": "conv4_2",
            "28": "conv5_1",
        }
    features = {}
    output = image
    for name, layer in model._modules.items():
        output = layer(output)
        if name in layers:
            features[layers[name]] = output
    return features


def gram_matrix(tensor):
    _, channels, height, width = tensor.size()
    features = tensor.reshape(channels, height * width)
    return torch.mm(features, features.t())


def run_style_transfer(content_path, style_path, output_path, steps=300, max_size=512):
    content = load_image(content_path, max_size=max_size)
    style = load_image(style_path, shape=content.shape[-2:])

    weights = models.VGG19_Weights.DEFAULT
    vgg = models.vgg19(weights=weights).features.to(DEVICE).eval()
    for parameter in vgg.parameters():
        parameter.requires_grad_(False)

    content_features = get_features(content, vgg)
    style_features = get_features(style, vgg)
    style_grams = {name: gram_matrix(value) for name, value in style_features.items()}

    target = content.clone().requires_grad_(True)
    style_weights = {
        "conv1_1": 1.0,
        "conv2_1": 0.8,
        "conv3_1": 0.5,
        "conv4_1": 0.3,
        "conv5_1": 0.1,
    }
    optimizer = optim.Adam([target], lr=0.003)

    for step in range(1, steps + 1):
        target_features = get_features(target, vgg)
        content_loss = torch.mean(
            (target_features["conv4_2"] - content_features["conv4_2"]) ** 2
        )
        style_loss = sum(
            style_weights[name] * torch.mean(
                (gram_matrix(target_features[name]) - style_grams[name]) ** 2
            )
            for name in style_weights
        )
        total_loss = 1e4 * content_loss + 1e2 * style_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == steps:
            print(f"Step {step}/{steps}, loss: {total_loss.item():.4f}")

    result = im_convert(target)
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f"Saved stylized image to: {output_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Apply neural style transfer with VGG19.")
    parser.add_argument("content_image", type=Path, help="Path to the content image")
    parser.add_argument("style_image", type=Path, help="Path to the style reference image")
    parser.add_argument("--output", type=Path, default=Path("stylized_output.png"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--max-size", type=int, default=512)
    args = parser.parse_args()

    if args.steps < 1 or args.max_size < 1:
        parser.error("--steps and --max-size must be positive integers")
    for image_path in (args.content_image, args.style_image):
        if not image_path.is_file():
            parser.error(f"Image file does not exist: {image_path}")

    result = run_style_transfer(
        args.content_image, args.style_image, args.output,
        steps=args.steps, max_size=args.max_size,
    )
    plt.imshow(result)
    plt.axis("off")
    plt.title("Stylized Image")
    plt.show()


if __name__ == "__main__":
    main()
