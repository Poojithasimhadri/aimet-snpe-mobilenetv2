# =====================================================
# IMPORT LIBRARIES
# =====================================================

import torch
import torchvision.models as models
from torch.utils.data import DataLoader, TensorDataset

# AIMET AdaRound APIs
from aimet_torch.adaround.adaround_weight import (
    Adaround,
    AdaroundParameters
)


# =====================================================
# STEP 1: LOAD PRETRAINED MODEL
# =====================================================

# Load MobileNetV2 pretrained on ImageNet
model = models.mobilenet_v2(weights="DEFAULT")

# Inference mode
model.eval()

print("Model Loaded")


# =====================================================
# STEP 2: CREATE CALIBRATION DATASET
# =====================================================

# AdaRound requires representative data
# to understand activation distributions.

dummy_data = torch.randn(
    20, 3, 224, 224
)

# Convert tensor into dataset
dataset = TensorDataset(dummy_data)

# Create mini-batches
data_loader = DataLoader(
    dataset,
    batch_size=5
)

print("DataLoader Created")


# =====================================================
# STEP 3: DEFINE FORWARD FUNCTION
# =====================================================

# AIMET uses this function
# to run inference during optimization.

def forward_fn(model, inputs):
    return model(inputs[0])


# =====================================================
# STEP 4: CREATE ADAROUND PARAMETERS
# =====================================================

params = AdaroundParameters(

    # Calibration dataset
    data_loader=data_loader,

    # Number of batches used
    num_batches=4,

    # Optimization iterations
    default_num_iterations=10,

    # Forward function
    forward_fn=forward_fn
)

print("Adaround Parameters Created")


# =====================================================
# STEP 5: APPLY ADAROUND
# =====================================================

print("Starting AdaRound...")

quantized_model = Adaround.apply_adaround(

    model=model,

    dummy_input=torch.randn(
        1,3,224,224
    ),

    params=params,

    path="./output",

    filename_prefix="mobilenet_adaround"
)

print("AdaRound Completed")


# =====================================================
# STEP 6: RESULTS SAVED
# =====================================================

print("Model Saved in ./output")
