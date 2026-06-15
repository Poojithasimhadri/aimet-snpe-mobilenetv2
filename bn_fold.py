# =====================================================
# IMPORT LIBRARIES
# =====================================================

# TorchVision provides pretrained models
import torchvision.models as models

# AIMET API for BatchNorm Folding
from aimet_torch.batch_norm_fold import fold_all_batch_norms


# =====================================================
# STEP 1: LOAD PRETRAINED MODEL
# =====================================================

# Load MobileNetV2 pretrained on ImageNet
#
# Why?
# We want to optimize a trained model before
# quantization and deployment.
model = models.mobilenet_v2(weights="DEFAULT")

# Set model to inference mode
#
# Disables:
# - Dropout
# - BatchNorm statistics updates
model.eval()


# =====================================================
# STEP 2: BEFORE OPTIMIZATION
# =====================================================

print("Before BN Folding")


# =====================================================
# STEP 3: APPLY BATCHNORM FOLDING
# =====================================================

# AIMET searches for patterns like:
#
# Conv --> BatchNorm
#
# and merges BatchNorm parameters
# into Conv weights and bias.
#
# Result:
#
# Conv --> BatchNorm
#
# becomes
#
# Optimized Conv
#
# This reduces runtime operations
# and improves quantization accuracy.
fold_all_batch_norms(
    model,
    input_shapes=(1, 3, 224, 224)
)


# =====================================================
# STEP 4: COMPLETED
# =====================================================

print("BN Folding Completed")
