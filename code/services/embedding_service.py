import torch
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)

# Remove final classification layer
model.fc = torch.nn.Identity()

# Set model to evaluation mode
model.eval()
preprocess = weights.transforms()

def generate_embedding(image):
    """
    Generate a 512-dimensional feature vector from a PIL image.

    Args:
        image: PIL.Image object

    Returns:
        NumPy array of shape (512,), dtype float32
    """
    image = image.convert("RGB")
    image_tensor = preprocess(image)
    image_tensor = image_tensor.unsqueeze(0)
    with torch.inference_mode():
        embedding = model(image_tensor)
    embedding = F.normalize(embedding, p=2, dim=1)
    return embedding.squeeze(0).numpy()