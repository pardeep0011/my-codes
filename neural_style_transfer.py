# neural_style_transfer.py (can also be pasted into a Jupyter Notebook)

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import copy

# ----- 1. Load and preprocess images -----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_image(image_path, max_size=512, shape=None):
    image = Image.open(image_path).convert('RGB')

    size = max_size if max(image.size) > max_size else max(image.size)
    if shape:
        size = shape

    in_transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225))
    ])

    image = in_transform(image).unsqueeze(0)
    return image.to(device)

def im_convert(tensor):
    image = tensor.to("cpu").clone().detach()
    image = image.squeeze(0)
    image = transforms.ToPILImage()(image)
    return image

# ----- 2. Load content and style images -----
content_path = "d:/cursor/1000003938.jpg"
  # Your photo
style_path = "d:/cursor/1000003939.jpg"
     # Artwork style

content = load_image(content_path)
style = load_image(style_path, shape=content.shape[-2:])

# ----- 3. Define the model -----
vgg = models.vgg19(pretrained=True).features.to(device).eval()

# Freeze model parameters
for param in vgg.parameters():
    param.requires_grad_(False)

# ----- 4. Feature extraction layers -----
def get_features(image, model, layers=None):
    if layers is None:
        layers = {
            '0': 'conv1_1',
            '5': 'conv2_1',
            '10': 'conv3_1',
            '19': 'conv4_1',
            '21': 'conv4_2',  # content representation
            '28': 'conv5_1'
        }

    features = {}
    x = image
    for name, layer in model._modules.items():
        x = layer(x)
        if name in layers:
            features[layers[name]] = x

    return features

# ----- 5. Gram matrix -----
def gram_matrix(tensor):
    b, c, h, w = tensor.size()
    tensor = tensor.view(c, h * w)
    gram = torch.mm(tensor, tensor.t())
    return gram

# ----- 6. Extract features -----
content_features = get_features(content, vgg)
style_features = get_features(style, vgg)

# Style gram matrices
style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_features}

# ----- 7. Initialize target image -----
target = content.clone().requires_grad_(True).to(device)

# ----- 8. Define style weights and optimizer -----
style_weights = {
    'conv1_1': 1.0,
    'conv2_1': 0.8,
    'conv3_1': 0.5,
    'conv4_1': 0.3,
    'conv5_1': 0.1
}

content_weight = 1e4
style_weight = 1e2

optimizer = optim.Adam([target], lr=0.003)

# ----- 9. Run the style transfer -----
steps = 300  # Try up to 1000 for better quality

for step in range(1, steps+1):
    target_features = get_features(target, vgg)
    
    content_loss = torch.mean((target_features['conv4_2'] - content_features['conv4_2'])**2)
    
    style_loss = 0
    for layer in style_weights:
        target_feature = target_features[layer]
        target_gram = gram_matrix(target_feature)
        style_gram = style_grams[layer]
        layer_loss = style_weights[layer] * torch.mean((target_gram - style_gram)**2)
        style_loss += layer_loss
    
    total_loss = content_weight * content_loss + style_weight * style_loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step}, Total Loss: {total_loss.item():.4f}")

# ----- 10. Display Result -----
final_image = im_convert(target)

plt.figure(figsize=(10, 5))
plt.imshow(final_image)
plt.axis('off')
plt.title("Stylized Image")
plt.show()
