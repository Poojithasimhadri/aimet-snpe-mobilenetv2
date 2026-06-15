# =====================================================
# IMPORT LIBRARIES
# =====================================================

# PyTorch Framework
import torch

# TorchVision provides pretrained models
import torchvision.models as models

# AIMET Cross Layer Equalization API
from aimet_torch.cross_layer_equalization import equalize_model


# =====================================================
# STEP 1: LOAD PRETRAINED MODEL
# =====================================================

# Load MobileNetV2 pretrained on ImageNet
#
# This model is already trained and ready
# for optimization.
model = models.mobilenet_v2(weights="DEFAULT")

# Set model to inference mode.
#
# Disables:
# - Dropout
# - BatchNorm statistics updates
model.eval()


# =====================================================
# STEP 2: CREATE DUMMY INPUT
# =====================================================

# AIMET needs an example input tensor
# to understand network structure
# and tensor dimensions.
#
# Shape:
# Batch Size = 1
# Channels = 3 (RGB)
# Height = 224
# Width = 224
dummy_input = torch.randn(
    1, 3, 224, 224
)


# =====================================================
# STEP 3: START CROSS LAYER EQUALIZATION
# =====================================================

print("Running CLE...")


# =====================================================
# STEP 4: APPLY CROSS LAYER EQUALIZATION
# =====================================================

# CLE analyzes consecutive layers and
# balances weight ranges between them.
#
# Example:
#
# Conv1 weights range:
#    [-100, 100]
#
# Conv2 weights range:
#    [-0.01, 0.01]
#
# Such imbalance causes large
# quantization errors.
#
# CLE rescales both layers so that
# weight distributions become balanced.
equalize_model(
    model,
    dummy_input=dummy_input
)


# =====================================================
# STEP 5: COMPLETED
# =====================================================

print("CLE Completed")
print("Ready for Bias Correction")
