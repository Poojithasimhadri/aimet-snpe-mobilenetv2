# =====================================================
# IMPORT LIBRARIES
# =====================================================

# PyTorch framework
import torch

# Pretrained models from TorchVision
import torchvision.models as models

# AIMET Cross Layer Equalization API
from aimet_torch.cross_layer_equalization import equalize_model


# =====================================================
# STEP 1: LOAD PRETRAINED MODEL
# =====================================================

# Load MobileNetV2 with pretrained ImageNet weights.
#
# Why?
# We want to optimize an already trained model
# before quantization.
model = models.mobilenet_v2(weights="DEFAULT")

# Switch model to inference mode.
#
# Disables:
# - Dropout
# - BatchNorm updates
model.eval()


# =====================================================
# STEP 2: CREATE DUMMY INPUT
# =====================================================

# Dummy input represents one image.
#
# Shape:
# Batch Size = 1
# Channels = 3 (RGB)
# Height = 224
# Width = 224
#
# Required because AIMET needs tensor shapes
# to analyze layer connections.
dummy_input = torch.randn(
    1, 3, 224, 224
)

print("Before CLE")


# =====================================================
# STEP 3: APPLY CROSS LAYER EQUALIZATION
# =====================================================

# CLE automatically adjusts weights
# between consecutive layers.
#
# Example:
#
# Conv1 output scale = 100
# Conv2 input scale = 0.01
#
# Large imbalance causes:
# - Quantization errors
# - Accuracy loss
#
# CLE redistributes weights:
#
# Conv1 scale = 10
# Conv2 scale = 0.1
#
# Overall computation remains unchanged
# but quantization becomes more accurate.
equalize_model(
    model,
    dummy_input=dummy_input
)

print("CLE Completed")
