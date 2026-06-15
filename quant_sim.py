# =====================================================
# IMPORT LIBRARIES
# =====================================================

import torch
import torchvision.models as models

# AIMET Quantization Simulator
from aimet_torch.quantsim import QuantizationSimModel


# =====================================================
# STEP 1: LOAD PRETRAINED MODEL
# =====================================================

print("Loading MobileNetV2...")

# Load pretrained MobileNetV2
model = models.mobilenet_v2(weights="DEFAULT")

# Set inference mode
model.eval()


# =====================================================
# STEP 2: CREATE DUMMY INPUT
# =====================================================

# Example input image
#
# Batch = 1
# Channels = 3
# Height = 224
# Width = 224
dummy_input = torch.randn(
    1,3,224,224
)


# =====================================================
# STEP 3: RUN FP32 INFERENCE
# =====================================================

print("\nRunning FP32 Inference...")

# Original floating point output
fp32_output = model(dummy_input)

print(
    "FP32 Output Shape:",
    fp32_output.shape
)


# =====================================================
# STEP 4: CREATE QUANTIZATION SIMULATOR
# =====================================================

print("\nCreating Quantization Simulation...")

# AIMET inserts fake quantization
# nodes into the network
sim = QuantizationSimModel(
    model=model,
    dummy_input=dummy_input
)

print("Quantization Simulation Created")


# =====================================================
# STEP 5: CALIBRATION FUNCTION
# =====================================================

# AIMET uses calibration data
# to determine activation ranges.

def forward_pass(model, _):
    model(dummy_input)


# =====================================================
# STEP 6: COMPUTE ENCODINGS
# =====================================================

print("\nComputing Encodings...")

# Calculates:
#
# min
# max
# scale
# zero-point
#
# for every tensor
sim.compute_encodings(
    forward_pass,
    None
)

print("Encodings Computed")


# =====================================================
# STEP 7: RUN QUANTIZED SIMULATION
# =====================================================

print("\nRunning Quantized Simulation...")

# Fake INT8 inference
quant_output = sim.model(
    dummy_input
)

print(
    "Quantized Output Shape:",
    quant_output.shape
)


# =====================================================
# STEP 8: EXPORT QUANTIZED MODEL
# =====================================================

print("\nExporting Quantized Model...")

sim.export(
    path="./output",
    filename_prefix="mobilenet_quant",
    dummy_input=dummy_input
)

print("Export Complete")


# =====================================================
# FINISHED
# =====================================================

print(
    "\nAIMET Workflow Completed Successfully"
)
