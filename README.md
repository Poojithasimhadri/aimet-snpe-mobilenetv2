# AIMET Optimization Framework

AIMET (AI Model Efficiency Toolkit) is Qualcomm's open-source toolkit for optimizing deep learning models before deployment on edge devices. AIMET improves model efficiency through quantization-aware optimization techniques while preserving model accuracy.

---

# Overview

This project demonstrates the complete AIMET optimization workflow using a pretrained MobileNetV2 model.

The optimization pipeline includes:

* Model Loading
* BatchNorm Folding
* Cross Layer Equalization (CLE)
* Bias Correction
* Quantization Simulation (QuantSim)
* AdaRound Optimization
* ONNX Export

---

# AIMET Optimization Pipeline

```text
PyTorch MobileNetV2
        │
        ▼
BatchNorm Folding
        │
        ▼
Cross Layer Equalization
        │
        ▼
Bias Correction
        │
        ▼
Quantization Simulation
        │
        ▼
AdaRound
        │
        ▼
Optimized Quantized Model
        │
        ▼
ONNX Export
```

---

# Project Structure

```text
aimet_demo/
│
├── load_model.py
├── bn_fold.py
├── cle.py
├── bias_correction.py
├── quant_sim.py
├── adaround.py
├── export_onnx.py
│
├── output/
│   ├── mobilenet_quant.encodings
│   ├── mobilenet_quant_torch.encodings
│   ├── mobilenet_quant.onnx
│   ├── mobilenet_quant.pth
│   └── mobilenet_adaround.encodings
│
└── mobilenet_aimet.onnx
```

---

# Features

| Feature                  | Description                                 |
| ------------------------ | ------------------------------------------- |
| BatchNorm Folding        | Merges BatchNorm into Convolution layers    |
| Cross Layer Equalization | Balances weight distributions across layers |
| Bias Correction          | Corrects output drift after optimization    |
| Quantization Simulation  | Simulates INT8 execution                    |
| AdaRound                 | Learns optimal weight rounding              |
| ONNX Export              | Generates deployment-ready ONNX model       |

---

# Step 1: Load MobileNetV2

### File

```text
load_model.py
```

### Purpose

* Load pretrained MobileNetV2
* Set model to evaluation mode
* Verify model loading

### Output

```bash
Model loaded successfully
```

---

# Step 2: BatchNorm Folding

### File

```text
bn_fold.py
```

### Purpose

Combines BatchNorm layers with Convolution layers.

### Benefits

* Reduces computational complexity
* Lowers inference latency
* Improves deployment efficiency

### Flow

```text
Convolution
      +
BatchNorm
      │
      ▼
Single Optimized Convolution
```

---

# Step 3: Cross Layer Equalization (CLE)

### File

```text
cle.py
```

### Purpose

Balances weight distributions between neighboring layers.

### Benefits

* Reduces quantization error
* Improves INT8 model accuracy
* Stabilizes activation ranges

### Flow

```text
Layer A
   │
   ▼
Weight Scaling
   │
   ▼
Layer B
```

---

# Step 4: Bias Correction

### File

```text
bias_correction.py
```

### Purpose

Corrects output shifts introduced after equalization and quantization.

### Benefits

* Improves post-quantization accuracy
* Reduces output drift
* Enhances model stability

---

# Step 5: Quantization Simulation (QuantSim)

### File

```text
quant_sim.py
```

### Purpose

Simulates INT8 inference while running internally in FP32.

### Benefits

* Estimates quantization impact
* Generates encoding files
* Evaluates deployment readiness

### Flow

```text
FP32 Model
      │
      ▼
Fake Quantization
      │
      ▼
Compute Encodings
      │
      ▼
INT8 Simulation
```

### Generated Files

```text
mobilenet_quant.encodings
mobilenet_quant_torch.encodings
mobilenet_quant.onnx
mobilenet_quant.pth
```

---

# Step 6: AdaRound Optimization

### File

```text
adaround.py
```

### Purpose

Optimizes weight rounding decisions during quantization.

### Benefits

* Preserves model accuracy
* Reduces quantization loss
* Improves deployment performance

### Flow

```text
FP32 Weights
      │
      ▼
AdaRound Optimization
      │
      ▼
Optimized Quantized Weights
```

### Generated File

```text
mobilenet_adaround.encodings
```

---

# Step 7: Export ONNX

### File

```text
export_onnx.py
```

### Purpose

Converts optimized PyTorch model into ONNX format.

### Generated File

```text
mobilenet_aimet.onnx
```

### Flow

```text
PyTorch Model
      │
      ▼
torch.onnx.export()
      │
      ▼
mobilenet_aimet.onnx
```

---

# Running the AIMET Workflow

## Load Model

```bash
python load_model.py
```

## BatchNorm Folding

```bash
python bn_fold.py
```

## Cross Layer Equalization

```bash
python cle.py
```

## Bias Correction

```bash
python bias_correction.py
```

## Quantization Simulation

```bash
python quant_sim.py
```

## AdaRound Optimization

```bash
python adaround.py
```

## Export ONNX

```bash
python export_onnx.py
```

---

# Output Files

| File                            | Description                |
| ------------------------------- | -------------------------- |
| mobilenet_quant.pth             | Quantized PyTorch Model    |
| mobilenet_quant.onnx            | Quantized ONNX Model       |
| mobilenet_quant.encodings       | Quantization Encodings     |
| mobilenet_quant_torch.encodings | PyTorch Encodings          |
| mobilenet_adaround.encodings    | AdaRound Encodings         |
| mobilenet_aimet.onnx            | Final Optimized ONNX Model |

---

# Benefits of AIMET

## Accuracy Preservation

* Cross Layer Equalization improves quantization robustness
* Bias Correction minimizes output drift
* AdaRound reduces rounding loss

## Deployment Optimization

* Reduced model size
* Lower latency
* Faster inference
* Lower power consumption

## Hardware Compatibility

* Qualcomm Snapdragon Platforms
* SNPE Deployment
* QNN Runtime
* Edge AI Devices

---

# Applications

* Mobile AI
* Edge Computing
* IoT Devices
* Smart Cameras
* Automotive AI
* Robotics
* Industrial Automation

---

# Conclusion

AIMET provides an industry-standard optimization pipeline for deep learning models. Through BatchNorm Folding, Cross Layer Equalization, Bias Correction, Quantization Simulation, and AdaRound, AIMET significantly improves model efficiency while maintaining accuracy. The optimized model becomes deployment-ready for Qualcomm AI runtimes such as SNPE and QNN.
