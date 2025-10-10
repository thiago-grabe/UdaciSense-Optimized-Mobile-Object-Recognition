"""
UdaciSense Project: Post-Training Quantization Module

This module provides utilities for applying post-training quantization to PyTorch models,
supporting both static and dynamic quantization methods.
"""

import os
import copy
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.ao.quantization as tq
import torch.ao.quantization.quantize_fx as quantize_fx
from torch.utils.data import DataLoader
from tqdm import tqdm

# TODO: Make MobileNetV3_Household model quantizable using stubs
# Consider whether you want to quantize the whole model or parts of it only
class QuantizableMobileNetV3_Household(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        # Wrap the original model. For post-training quantization with FX we don't
        # need a special architecture, but we keep this class to allow optional
        # fusion hooks in case the user wants to quantize only submodules.
        self.model = original_model

    def forward(self, x):
        return self.model(x)
    
    def fuse_model(self) -> None:
        """
        Fuse conv, bn, relu layers for better quantization results

        Args:
            model: Model to fuse
        """
        print("Fusing layers...")

        # Get list of modules to fuse
        modules_to_fuse = []
        # This is a placeholder for eager-mode fusion. Since this module is used
        # alongside FX flow below, explicit fusion is not strictly necessary.
        # Keep the hook to preserve API compatibility.
        return None
        

def quantize_model(
    model: nn.Module,
    calibration_data_loader: Optional[DataLoader] = None,
    calibration_num_batches: Optional[int] = None,
    quantization_type: str = "dynamic",
    backend: str = "fbgemm",
) -> nn.Module:
    """Apply post-training quantization to a PyTorch model.
    
    Args:
        model: The original model to quantize
        calibration_data_loader: DataLoader for calibration data,
            required for static quantization
        calibration_num_batches: Number of batches to run calibration on
        quantization_type: Type of quantization to apply:
            - "dynamic": Dynamic quantization (weights are quantized, activations quantized during inference)
            - "static": Static quantization (weights and activations are pre-quantized)
        backend: Quantization backend, either "fbgemm" (x86) or "qnnpack" (ARM)
            
    Returns:
        Quantized model
        
    Raises:
        ValueError: If an unsupported backend or quantization type is specified,
                   or if static quantization is requested without calibration data
    """
    # Verify backend
    if backend not in ["fbgemm", "qnnpack"]:
        raise ValueError("Backend must be either 'fbgemm' (x86) or 'qnnpack' (ARM)")
    
    # Create a copy of the model for quantization
    model_to_quantize = copy.deepcopy(model)
    
    # Set model to evaluation mode
    model_to_quantize.eval()
    
    # NOTE: Feel free to not implement all quantization types
    # Apply quantization based on type
    if quantization_type.lower() == "dynamic":
        return _apply_dynamic_quantization(model_to_quantize, backend)
    elif quantization_type.lower() == "static":
        if calibration_data_loader is None:
            raise ValueError("Static quantization requires a calibration_data_loader")
        return _apply_static_quantization(model_to_quantize, calibration_data_loader, calibration_num_batches, backend)
    else:
        raise ValueError(f"Unsupported quantization type: {quantization_type}")

# TODO: Implement dynamic quantization, if selected
# Remember to look at built-in pytorch functionalities whenever possible
def _apply_dynamic_quantization(
    model: nn.Module,
    backend: str = "fbgemm"
) -> nn.Module:
    """Apply dynamic quantization to a model.
    
    Dynamic quantization quantizes weights ahead of time but quantizes activations
    dynamically during inference.
    
    Args:
        model: Model to quantize (in eval mode)
        backend: Quantization backend ("fbgemm" for x86, "qnnpack" for ARM)
        
    Returns:
        Dynamically quantized model
    """
    # Move to CPU as dynamic/static quantization backends run on CPU
    model = model.to(torch.device('cpu'))
    model.eval()
    
    # Set the backend - this is required before quantization
    torch.backends.quantized.engine = backend
    
    # Apply dynamic quantization to common modules (Linear/Conv1d/LSTM etc.)
    # Keep it conservative to avoid unsupported ops; Linear gives most gains.
    quantized = tq.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8
    )
    return quantized
                

# TODO: Implement static quantization, if selected
# Remember to look at built-in pytorch functionalities whenever possible
# And that you first need to prepare the model for quantization, then apply calibration, and finally convert the model to quantized
def _apply_static_quantization(
    model: nn.Module,
    calibration_data_loader: DataLoader,
    calibration_num_batches: Optional[int] = None,
    backend: str = "fbgemm",
) -> nn.Module:
    """Apply static quantization to a model using provided calibration data.
    
    Static quantization quantizes both weights and activations ahead of time.
    
    Args:
        model: Model to quantize (in eval mode)
        calibration_data_loader: DataLoader for calibration data
        calibration_num_batches: Number of batches to use for calibration
        backend: Quantization backend, either "fbgemm" (x86) or "qnnpack" (ARM)
        
    Returns:
        Statically quantized model
    """
    print("Applying static quantization...")
    
    # If calibration_num_batches is not specified, use all available batches
    if calibration_num_batches is None:
        calibration_num_batches = len(calibration_data_loader)
        
    # Use FX graph mode static quantization which requires minimal model changes
    torch.backends.quantized.engine = backend
    model = model.to(torch.device('cpu'))
    model.eval()

    # Example inputs required by FX prepare
    example_inputs = next(iter(calibration_data_loader))[0][:1]  # one sample

    # Configure default qconfig mapping
    qconfig_mapping = tq.get_default_qconfig_mapping(backend)

    # Prepare with FX
    prepared = quantize_fx.prepare_fx(model, qconfig_mapping, example_inputs)

    # Calibration loop (no gradients)
    prepared.eval()
    num_seen = 0
    with torch.no_grad():
        for inputs, _ in tqdm(calibration_data_loader, total=calibration_num_batches, desc="Calibrating"):
            prepared(inputs[:1])  # a small batch is enough for observers
            num_seen += 1
            if num_seen >= calibration_num_batches:
                break

    # Convert to quantized model
    quantized = quantize_fx.convert_fx(prepared)
    return quantized