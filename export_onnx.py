# =====================================================
# IMPORT REQUIRED LIBRARIES
# =====================================================

# PyTorch framework
import torch

# Pretrained computer vision models
import torchvision.models as models

# AIMET AdaRound APIs
from aimet_torch.adaround.adaround_weight import Adaround, AdaroundParameters

# Utilities for creating calibration dataset
from torch.utils.data import DataLoader, TensorDataset


# =====================================================
# STEP 1: LOAD PRETRAINED MOBILENETV2 MODEL
# =====================================================

# Load MobileNetV2 with ImageNet pretrained weights.
#
# Why?
# The model has already been trained on millions of images.
# We use it as the baseline model before optimization.
model = models.mobilenet_v2(
    weights=models.MobileNet_V2_Weights.DEFAULT
)

# Set model to inference mode.
#
# Why?
# Disable training-specific operations like:
# - Dropout
# - BatchNorm updates
model.eval()

print("Model loaded")


# =====================================================
# STEP 2: CREATE CALIBRATION DATASET
# =====================================================

# Generate 20 random images.
#
# Shape:
# 20 -> number of samples
# 3  -> RGB channels
# 224x224 -> image resolution expected by MobileNetV2
dummy_data = torch.randn(20, 3, 224, 224)

# Convert tensor into dataset format.
dataset = TensorDataset(dummy_data)

# Create DataLoader.
#
# batch_size=5 means:
# 20 images / 5 images per batch = 4 batches
data_loader = DataLoader(
    dataset,
    batch_size=5
)


# =====================================================
# FORWARD FUNCTION
# =====================================================

# AdaRound needs a way to execute the model.
#
# TensorDataset returns a tuple:
# (image,)
#
# inputs[0] extracts the actual image tensor.
def forward_fn(model, inputs):
    return model(inputs[0])


# =====================================================
# STEP 3: ADAROUND PARAMETERS
# =====================================================

# Create AdaRound configuration.
params = AdaroundParameters(

    # Calibration dataset
    data_loader=data_loader,

    # Number of batches used for optimization
    num_batches=4,

    # Number of optimization iterations
    #
    # Higher value:
    # Better accuracy
    # More execution time
    default_num_iterations=10,

    # Function used to run model inference
    forward_fn=forward_fn
)


# =====================================================
# DUMMY INPUT FOR MODEL TRACING
# =====================================================

# Required by AIMET to understand
# network architecture and tensor shapes.
dummy_input = torch.randn(1, 3, 224, 224)

print("Running AdaRound...")


# =====================================================
# STEP 4: APPLY ADAROUND
# =====================================================

# AdaRound optimizes quantized weights.
#
# Standard Quantization:
#
# 1.76 -> 2
# 1.24 -> 1
#
# AdaRound learns whether rounding
# up or down gives lower accuracy loss.
#
# Result:
# Better INT8 model accuracy.
adaround_model = Adaround.apply_adaround(

    # Original FP32 model
    model=model,

    # Sample input
    dummy_input=dummy_input,

    # AdaRound configuration
    params=params,

    # Directory to save encodings
    path="./output",

    # Output encoding filename
    filename_prefix="mobilenet_adaround"
)

print("AdaRound completed")


# =====================================================
# STEP 5: EXPORT TO ONNX
# =====================================================

print("Exporting ONNX...")

# Convert optimized PyTorch model to ONNX.
#
# ONNX is an intermediate format
# supported by Qualcomm SNPE.
torch.onnx.export(

    # Optimized model
    adaround_model,

    # Example input
    dummy_input,

    # Output file
    "mobilenet_aimet.onnx",

    # Save weights inside ONNX
    export_params=True,

    # ONNX operator version
    opset_version=18,

    # Input tensor name
    input_names=["input"],

    # Output tensor name
    output_names=["output"]
)

print("ONNX export completed → mobilenet_aimet.onnx")
