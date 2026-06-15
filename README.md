# AIMET + SNPE Optimization Framework

AIMET (AI Model Efficiency Toolkit) is Qualcomm's open-source toolkit for optimizing deep learning models before deployment on edge devices. This project demonstrates an end-to-end workflow using AIMET and SNPE to optimize, quantize, and deploy a MobileNetV2 model on Qualcomm Snapdragon platforms.

---

# Overview

This project demonstrates the complete AIMET optimization and SNPE deployment workflow using a pretrained MobileNetV2 model.

The optimization pipeline includes:

* Model Loading
* BatchNorm Folding
* Cross Layer Equalization (CLE)
* Bias Correction
* Quantization Simulation (QuantSim)
* AdaRound Optimization
* ONNX Export
* SNPE DLC Conversion
* SNPE INT8 Quantization

---

# Complete Deployment Pipeline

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
Optimized PyTorch Model
        │
        ▼
ONNX Export
        │
        ▼
mobilenet_aimet.onnx
        │
        ▼
SNPE DLC Conversion
        │
        ▼
mobilenet.dlc
        │
        ▼
SNPE INT8 Quantization
        │
        ▼
mobilenet_quantized.dlc
```

---

# SNPE Deployment

## Convert ONNX to DLC

```bash
snpe-onnx-to-dlc \
--input_network mobilenet_aimet.onnx \
--output_path mobilenet.dlc
```

## Quantize DLC to INT8

```bash
snpe-dlc-quantize \
--input_dlc mobilenet.dlc \
--input_list input.txt \
--output_dlc mobilenet_quantized.dlc
```

---

# Optimization Results

| Metric            | FP32 DLC    | INT8 Quantized DLC |
| ----------------- | ----------- | ------------------ |
| Model Size        | 14 MB       | 3.5 MB             |
| Data Type         | Float_32    | uFxp_8 (INT8)      |
| Parameters        | 3,416,456   | 3,416,456          |
| MACs              | 280 Million | 280 Million        |
| Model Compression | -           | ~75% Reduction     |

---

# Output Artifacts

| File                            | Description             |
| ------------------------------- | ----------------------- |
| mobilenet_quant.pth             | Quantized PyTorch Model |
| mobilenet_quant.onnx            | Quantized ONNX Model    |
| mobilenet_quant.encodings       | Quantization Encodings  |
| mobilenet_quant_torch.encodings | PyTorch Encodings       |
| mobilenet_adaround.encodings    | AdaRound Encodings      |
| mobilenet_aimet.onnx            | Optimized ONNX Model    |
| mobilenet.dlc                   | FP32 SNPE DLC           |
| mobilenet_quantized.dlc         | INT8 Quantized SNPE DLC |

---

# Key Achievements

* Applied AIMET optimization techniques

  * BatchNorm Folding
  * Cross Layer Equalization
  * Bias Correction
  * Quantization Simulation
  * AdaRound

* Exported optimized model to ONNX

* Converted ONNX to SNPE DLC

* Successfully quantized DLC to INT8

* Reduced model size from 14 MB to 3.5 MB (~75% reduction)

* Generated deployment-ready model for Qualcomm Snapdragon devices

---

# Conclusion

This project demonstrates a complete Qualcomm AI deployment workflow. A MobileNetV2 model was optimized using AIMET, exported to ONNX, converted to SNPE DLC format, and quantized to INT8 for efficient edge deployment. The final quantized model achieved approximately 75% model size reduction while remaining compatible with Qualcomm AI runtimes such as SNPE and QNN.
