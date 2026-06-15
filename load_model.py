# Import PyTorch library
# Used for loading and running deep learning models
import torch

# Import torchvision's pre-trained models package
# Contains popular CNN architectures like MobileNet, ResNet, VGG, etc.
import torchvision.models as models

# Load the pre-trained MobileNetV2 model
# weights="DEFAULT" downloads and loads ImageNet-trained weights
model = models.mobilenet_v2(weights="DEFAULT")

# Set the model to Evaluation Mode
# Disables training-specific operations such as:
#   - Dropout
#   - Batch Normalization updates
# Required before performing inference
model.eval()

# Confirmation message indicating model was loaded successfully
print("Model loaded successfully")
