# Import PyTorch library
# PyTorch provides tensors, neural network operations,
# automatic differentiation, and model execution.
import torch

# Import pre-trained models from torchvision
# torchvision contains popular CNN architectures such as
# ResNet, MobileNet, VGG, EfficientNet, etc.
import torchvision.models as models


# Load MobileNetV2 model with pre-trained ImageNet weights.
# weights="DEFAULT" downloads and loads weights already trained
# on the ImageNet dataset (1000 classes).
#
# Why?
# Instead of training from scratch, we use a model that already
# learned useful image features from millions of images.
model = models.mobilenet_v2(weights="DEFAULT")


# Switch model to Evaluation Mode.
#
# Why?
# During inference/testing we don't want training behaviors such as:
# - Dropout randomness
# - BatchNorm statistics updates
#
# So model.eval() ensures consistent predictions.
model.eval()


# Create a dummy input tensor.
#
# Shape = (Batch Size, Channels, Height, Width)
#        = (1, 3, 224, 224)
#
# Explanation:
# 1   -> One image
# 3   -> RGB channels
# 224 -> Height
# 224 -> Width
#
# torch.randn() generates random floating-point values.
dummy_input = torch.randn(1, 3, 224, 224)


# Run inference through the neural network.
#
# Input Image --> MobileNetV2 --> Output Scores
#
# The output contains classification scores (logits)
# for all 1000 ImageNet classes.
output = model(dummy_input)


# Display output tensor shape.
#
# Expected Shape:
# (1, 1000)
#
# Meaning:
# 1 image processed
# 1000 class scores generated
print("Output Shape:", output.shape)
