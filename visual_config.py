"""
Visual Configuration for Camera and Image Enhancement

This module contains configuration parameters for optimizing camera settings
and image enhancement for better face detection in various lighting conditions.
"""

# Camera Settings
CAMERA_CONFIG = {
    'brightness': 0.8,      # Range: 0.0 to 1.0 (increase for darker environments)
    'contrast': 0.8,        # Range: 0.0 to 1.0 (increase for better definition)
    'saturation': 0.6,      # Range: 0.0 to 1.0 (color intensity)
    'exposure': -1,         # Auto exposure (-1) or manual value
    'gain': 0.5,            # Range: 0.0 to 1.0 (sensor gain)
    'gamma': 0.7,           # Range: 0.1 to 3.0 (gamma correction)
    'auto_exposure': True,  # Enable auto exposure
    'fps': 30,              # Target FPS
    'width': 640,           # Frame width
    'height': 480,          # Frame height
}

# Image Enhancement Settings
ENHANCEMENT_CONFIG = {
    'enable_clahe': True,           # Enable CLAHE (Contrast Limited Adaptive Histogram Equalization)
    'clahe_clip_limit': 3.0,        # CLAHE clip limit (higher = more contrast)
    'clahe_grid_size': (8, 8),      # CLAHE grid size
    'gamma_correction': 0.7,        # Gamma correction value (< 1.0 brightens, > 1.0 darkens)
    'brightness_boost': 30,         # Additional brightness boost (0-100)
    'contrast_boost': 1.2,          # Contrast multiplier (1.0 = no change)
    'denoise_strength': 10,         # Denoising strength (0 = no denoising)
    'sharpen_kernel_size': 3,       # Sharpening kernel size (0 = no sharpening)
    'sharpen_strength': 0.5,        # Sharpening strength
}

# Face Detection Settings for Low Light
DETECTION_CONFIG = {
    'dnn_confidence_threshold': 0.3,    # Lower threshold for dark conditions
    'haar_scale_factor': 1.05,          # Smaller scale factor for better detection
    'haar_min_neighbors': 3,            # Lower neighbors for more sensitive detection
    'haar_min_size': (20, 20),          # Smaller minimum size
    'enhance_for_detection': True,      # Apply enhancement before detection
    'detection_resize_factor': 1.0,     # Scale factor for detection (1.0 = no scaling)
}

# Visual Display Settings
DISPLAY_CONFIG = {
    'show_enhancement_info': True,      # Show enhancement parameters on screen
    'show_camera_info': True,           # Show camera settings
    'show_detection_zones': True,       # Show detection confidence zones
    'bbox_color': (0, 255, 0),          # Bounding box color (B, G, R)
    'text_color': (255, 255, 255),      # Text color
    'text_scale': 0.6,                  # Text scale
    'text_thickness': 2,                # Text thickness
}

# Presets for different lighting conditions
LIGHTING_PRESETS = {
    'bright': {
        'camera': {'brightness': 0.5, 'contrast': 0.6, 'gamma': 1.0},
        'enhancement': {'gamma_correction': 1.0, 'brightness_boost': 0, 'clahe_clip_limit': 2.0}
    },
    'normal': {
        'camera': {'brightness': 0.7, 'contrast': 0.7, 'gamma': 0.8},
        'enhancement': {'gamma_correction': 0.8, 'brightness_boost': 15, 'clahe_clip_limit': 2.5}
    },
    'dark': {
        'camera': {'brightness': 0.9, 'contrast': 0.9, 'gamma': 0.6},
        'enhancement': {'gamma_correction': 0.6, 'brightness_boost': 40, 'clahe_clip_limit': 4.0}
    },
    'very_dark': {
        'camera': {'brightness': 1.0, 'contrast': 1.0, 'gamma': 0.5},
        'enhancement': {'gamma_correction': 0.5, 'brightness_boost': 60, 'clahe_clip_limit': 5.0}
    }
}
