"""
ONNX Model Creation and Conversion Script

This script helps create or convert MobileNetV2-based age/gender classification models
to ONNX format with quantization support.

Requirements:
- onnx
- onnxruntime
- tensorflow (if converting from TensorFlow)
- torch (if converting from PyTorch)
"""

import os
import logging
import numpy as np
from typing import Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_dummy_onnx_model(save_path: str, input_size: int = 128) -> bool:
    """
    Create a dummy ONNX model for testing purposes.
    This creates a simple model structure that matches the expected input/output format.
    
    Args:
        save_path: Path to save the ONNX model
        input_size: Input image size (128 or 160)
    
    Returns:
        True if successful, False otherwise
    """
    try:
        import onnx
        from onnx import helper, TensorProto, numpy_helper
        
        # Define input - NCHW format (batch, channels, height, width)
        input_tensor = helper.make_tensor_value_info(
            'input', TensorProto.FLOAT, [1, 3, input_size, input_size]
        )
        
        # Define outputs
        age_output = helper.make_tensor_value_info(
            'age_output', TensorProto.FLOAT, [1, 8]  # 8 age bins
        )
        gender_output = helper.make_tensor_value_info(
            'gender_output', TensorProto.FLOAT, [1, 2]  # 2 gender classes
        )
        
        # Create dummy weights for a simple linear model
        # Global average pooling reduces spatial dimensions to 1x1
        pool_size = input_size * input_size * 3  # flattened input
        
        # Dummy weights for age classification
        age_weights = np.random.randn(8, pool_size).astype(np.float32) * 0.01
        age_weight_tensor = numpy_helper.from_array(age_weights, name='age_weights')
        
        age_bias = np.random.randn(8).astype(np.float32) * 0.01
        age_bias_tensor = numpy_helper.from_array(age_bias, name='age_bias')
        
        # Dummy weights for gender classification
        gender_weights = np.random.randn(2, pool_size).astype(np.float32) * 0.01
        gender_weight_tensor = numpy_helper.from_array(gender_weights, name='gender_weights')
        
        gender_bias = np.random.randn(2).astype(np.float32) * 0.01
        gender_bias_tensor = numpy_helper.from_array(gender_bias, name='gender_bias')
        
        # Create nodes for the computation graph
        # 1. Reshape input to flatten
        reshape_shape = helper.make_tensor(
            'reshape_shape', TensorProto.INT64, [2], [1, -1]
        )
        
        reshape_node = helper.make_node(
            'Reshape', 
            ['input', 'reshape_shape'], 
            ['flattened']
        )
        
        # 2. Age classification
        age_matmul = helper.make_node(
            'MatMul', 
            ['flattened', 'age_weights_T'], 
            ['age_logits']
        )
        
        age_add = helper.make_node(
            'Add', 
            ['age_logits', 'age_bias'], 
            ['age_pre_softmax']
        )
        
        age_softmax = helper.make_node(
            'Softmax', 
            ['age_pre_softmax'], 
            ['age_output'],
            axis=1
        )
        
        # 3. Gender classification
        gender_matmul = helper.make_node(
            'MatMul', 
            ['flattened', 'gender_weights_T'], 
            ['gender_logits']
        )
        
        gender_add = helper.make_node(
            'Add', 
            ['gender_logits', 'gender_bias'], 
            ['gender_pre_softmax']
        )
        
        gender_softmax = helper.make_node(
            'Softmax', 
            ['gender_pre_softmax'], 
            ['gender_output'],
            axis=1
        )
        
        # Transpose weight matrices for MatMul
        age_transpose = helper.make_node(
            'Transpose', 
            ['age_weights'], 
            ['age_weights_T']
        )
        
        gender_transpose = helper.make_node(
            'Transpose', 
            ['gender_weights'], 
            ['gender_weights_T']
        )
        
        # Create graph
        graph = helper.make_graph(
            [reshape_node, age_transpose, gender_transpose, 
             age_matmul, age_add, age_softmax,
             gender_matmul, gender_add, gender_softmax],
            'age_gender_model',
            [input_tensor],
            [age_output, gender_output],
            [reshape_shape, age_weight_tensor, age_bias_tensor, 
             gender_weight_tensor, gender_bias_tensor]
        )
        
        # Create model
        model = helper.make_model(graph, producer_name='dummy_model_creator')
        model.opset_import[0].version = 11  # Use older opset for compatibility
        model.ir_version = 7  # Use older IR version for compatibility
        
        # Check model
        onnx.checker.check_model(model)
        
        # Save model
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        onnx.save(model, save_path)
        
        logger.info(f"Dummy ONNX model created: {save_path}")
        return True
        
    except ImportError:
        logger.error("ONNX package not installed. Install with: pip install onnx")
        return False
    except Exception as e:
        logger.error(f"Failed to create dummy model: {e}")
        return False


def convert_tensorflow_to_onnx(tf_model_path: str, onnx_save_path: str) -> bool:
    """
    Convert TensorFlow model to ONNX format.
    
    Args:
        tf_model_path: Path to TensorFlow model (.h5 or SavedModel)
        onnx_save_path: Path to save ONNX model
    
    Returns:
        True if successful, False otherwise
    """
    try:
        import tensorflow as tf
        import tf2onnx
        
        # Load TensorFlow model
        model = tf.keras.models.load_model(tf_model_path)
        
        # Convert to ONNX
        onnx_model, _ = tf2onnx.convert.from_keras(model, opset=13)
        
        # Save ONNX model
        os.makedirs(os.path.dirname(onnx_save_path), exist_ok=True)
        with open(onnx_save_path, "wb") as f:
            f.write(onnx_model.SerializeToString())
        
        logger.info(f"TensorFlow model converted to ONNX: {onnx_save_path}")
        return True
        
    except ImportError:
        logger.error("tf2onnx package not installed. Install with: pip install tf2onnx")
        return False
    except Exception as e:
        logger.error(f"Failed to convert TensorFlow model: {e}")
        return False


def quantize_onnx_model(model_path: str, quantized_save_path: str) -> bool:
    """
    Quantize ONNX model to INT8 for better CPU performance.
    
    Args:
        model_path: Path to original ONNX model
        quantized_save_path: Path to save quantized model
    
    Returns:
        True if successful, False otherwise
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        # Quantize model
        quantize_dynamic(
            model_path,
            quantized_save_path,
            weight_type=QuantType.QInt8
        )
        
        logger.info(f"Model quantized: {quantized_save_path}")
        return True
        
    except ImportError:
        logger.error("ONNX Runtime quantization not available")
        return False
    except Exception as e:
        logger.error(f"Failed to quantize model: {e}")
        return False


def setup_model_directories():
    """Create necessary directories for models."""
    directories = [
        "Model/onnx",
        "Model/quantized"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")


def main():
    """
    Main function to demonstrate model creation and conversion.
    """
    logger.info("ONNX Model Setup Script")
    logger.info("=" * 50)
    
    # Setup directories
    setup_model_directories()
    
    # Create dummy model for testing
    dummy_model_path = "Model/onnx/age_gender_mobilenetv2_dummy.onnx"
    if create_dummy_onnx_model(dummy_model_path):
        logger.info("✓ Dummy ONNX model created successfully")
        
        # Try to quantize the dummy model
        quantized_path = "Model/quantized/age_gender_mobilenetv2_dummy_int8.onnx"
        if quantize_onnx_model(dummy_model_path, quantized_path):
            logger.info("✓ Dummy model quantized successfully")
    
    # Instructions for real model conversion
    logger.info("\n" + "=" * 50)
    logger.info("INSTRUCTIONS FOR REAL MODEL SETUP:")
    logger.info("=" * 50)
    logger.info("1. To use a real MobileNetV2 age/gender model:")
    logger.info("   - Train or obtain a MobileNetV2-based model with two heads")
    logger.info("   - Age head: 8 classes (age bins)")
    logger.info("   - Gender head: 2 classes (male/female)")
    logger.info("   - Input size: 128x128 or 160x160 RGB images")
    logger.info("")
    logger.info("2. Convert your trained model:")
    logger.info("   - TensorFlow: Use convert_tensorflow_to_onnx() function")
    logger.info("   - PyTorch: Use torch.onnx.export()")
    logger.info("   - Place converted model in Model/onnx/")
    logger.info("")
    logger.info("3. Create quantized version:")
    logger.info("   - Use quantize_onnx_model() function")
    logger.info("   - Place quantized model in Model/quantized/")
    logger.info("")
    logger.info("4. The enhanced detector will automatically:")
    logger.info("   - Look for quantized models first (INT8)")
    logger.info("   - Fall back to FP32 models if quantized not available")
    logger.info("   - Disable age/gender prediction if no ONNX model found")


if __name__ == "__main__":
    main()
