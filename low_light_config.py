"""
Configuration for Low Light Face Detection
==========================================

This file contains adjustable parameters for improving face detection 
in darker visual conditions. Modify these values based on your lighting 
environment and camera setup.
"""

# Detection Sensitivity Settings
DETECTION_CONFIDENCE_THRESHOLD = 0.3  # Lower = more sensitive (0.1-0.7)
HAAR_MIN_NEIGHBORS = 3                 # Lower = more sensitive (2-6)
HAAR_SCALE_FACTOR = 1.05              # Lower = more thorough (1.01-1.3)

# Image Enhancement Settings
CLAHE_CLIP_LIMIT = 3.0                # Higher = more contrast enhancement (1.0-5.0)
CLAHE_TILE_SIZE = (8, 8)              # Smaller = more local enhancement
GAMMA_CORRECTION_DARK = 1.5           # Higher = brighter for dark images (1.0-2.5)
GAMMA_CORRECTION_NORMAL = 1.2         # For moderately dark images (1.0-2.0)
BRIGHTNESS_THRESHOLD_DARK = 50        # Below this = very dark (0-100)
BRIGHTNESS_THRESHOLD_NORMAL = 80      # Below this = somewhat dark (50-150)

# Camera Settings
CAMERA_EXPOSURE = -4                  # Camera exposure compensation (-10 to 0)
CAMERA_GAIN = 30                      # Camera gain/ISO (0-100)
CAMERA_BRIGHTNESS = 0.6               # Camera brightness (0.0-1.0)
CAMERA_CONTRAST = 0.7                 # Camera contrast (0.0-1.0)

# Face Size Constraints
MIN_FACE_SIZE = 25                    # Minimum face size in pixels
MAX_FACE_SIZE = 300                   # Maximum face size in pixels

# Performance Settings
DETECTION_INTERVAL = 4                # Run detection every N frames (1-10)
MAX_FRAME_WIDTH = 400                 # Downscale to this width for detection

# Visual Enhancements for Display
ENABLE_BACKGROUND_BOXES = True        # Add background to text for visibility
TEXT_BACKGROUND_COLOR = (0, 0, 0)     # Background color for text
TEXT_COLOR = (0, 255, 255)            # Text color (BGR format)
BBOX_COLOR_DETECTION = (0, 255, 0)    # Bounding box color during detection (Green)
BBOX_COLOR_TRACKING = (0, 255, 255)   # Bounding box color during tracking (Yellow)

# Lighting Condition Presets
PRESETS = {
    'very_dark': {
        'detection_threshold': 0.2,
        'clahe_clip': 4.0,
        'gamma': 2.0,
        'camera_gain': 50,
        'camera_brightness': 0.8
    },
    'dark': {
        'detection_threshold': 0.3,
        'clahe_clip': 3.0,
        'gamma': 1.5,
        'camera_gain': 30,
        'camera_brightness': 0.6
    },
    'normal': {
        'detection_threshold': 0.5,
        'clahe_clip': 2.0,
        'gamma': 1.0,
        'camera_gain': 10,
        'camera_brightness': 0.5
    }
}

def get_preset(preset_name: str) -> dict:
    """
    Get configuration preset for specific lighting conditions.
    
    Args:
        preset_name: 'very_dark', 'dark', or 'normal'
        
    Returns:
        Dictionary with configuration values
    """
    return PRESETS.get(preset_name, PRESETS['normal'])

def apply_preset(preset_name: str):
    """
    Apply a preset to the global configuration variables.
    
    Args:
        preset_name: 'very_dark', 'dark', or 'normal'
    """
    global DETECTION_CONFIDENCE_THRESHOLD, CLAHE_CLIP_LIMIT, GAMMA_CORRECTION_DARK
    global CAMERA_GAIN, CAMERA_BRIGHTNESS
    
    preset = get_preset(preset_name)
    
    DETECTION_CONFIDENCE_THRESHOLD = preset['detection_threshold']
    CLAHE_CLIP_LIMIT = preset['clahe_clip']
    GAMMA_CORRECTION_DARK = preset['gamma']
    CAMERA_GAIN = preset['camera_gain']
    CAMERA_BRIGHTNESS = preset['camera_brightness']
    
    print(f"Applied preset: {preset_name}")
    print(f"Detection threshold: {DETECTION_CONFIDENCE_THRESHOLD}")
    print(f"CLAHE clip limit: {CLAHE_CLIP_LIMIT}")
    print(f"Gamma correction: {GAMMA_CORRECTION_DARK}")

# Tips for Different Lighting Conditions
LIGHTING_TIPS = """
TIPS FOR DIFFERENT LIGHTING CONDITIONS:
======================================

1. VERY DARK CONDITIONS:
   - Use 'very_dark' preset
   - Increase camera gain to 40-60
   - Lower detection threshold to 0.2-0.3
   - Enable all enhancement features

2. MODERATELY DARK:
   - Use 'dark' preset  
   - Adjust CLAHE clip limit to 3.0-4.0
   - Set gamma correction to 1.5-2.0

3. BACKLIT SUBJECTS:
   - Increase brightness boost (press 'b' key)
   - Use higher CLAHE clip limit (4.0+)
   - Consider repositioning light source

4. INCONSISTENT LIGHTING:
   - Enable adaptive enhancement
   - Use CLAHE for local contrast improvement
   - Lower detection interval for more frequent updates

5. WEBCAM OPTIMIZATION:
   - Disable auto-exposure if possible
   - Manually set exposure time
   - Increase ISO/gain settings
   - Use external lighting when possible

KEYBOARD CONTROLS IN APPLICATION:
- 'e': Toggle enhancement on/off
- 'b': Cycle brightness boost levels
- 'r': Reset face trackers
- 'q': Quit application
"""

if __name__ == "__main__":
    print(LIGHTING_TIPS)
    print("\nAvailable presets:", list(PRESETS.keys()))
    
    # Example usage
    apply_preset('dark')
