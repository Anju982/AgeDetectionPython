#!/usr/bin/env python3
"""
Camera Settings Reset Tool

This script helps reset camera settings to their defaults if the enhanced_detector
left your camera in a modified state.
"""

import cv2
import argparse
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def reset_camera_settings(camera_id=0, show_current=False):
    """
    Reset camera settings to default values.
    
    Args:
        camera_id: Camera ID to reset (default: 0)
        show_current: Whether to show current settings before reset
    """
    try:
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error(f"Could not open camera {camera_id}")
            return False
        
        if show_current:
            logger.info("Current camera settings:")
            logger.info(f"  Width: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
            logger.info(f"  Height: {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
            logger.info(f"  FPS: {cap.get(cv2.CAP_PROP_FPS)}")
            logger.info(f"  Auto Exposure: {cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)}")
            logger.info(f"  Exposure: {cap.get(cv2.CAP_PROP_EXPOSURE)}")
            logger.info(f"  Gain: {cap.get(cv2.CAP_PROP_GAIN)}")
            logger.info(f"  Brightness: {cap.get(cv2.CAP_PROP_BRIGHTNESS)}")
            logger.info(f"  Contrast: {cap.get(cv2.CAP_PROP_CONTRAST)}")
        
        # Reset to common default values
        logger.info("Resetting camera settings to defaults...")
        
        # Basic settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Exposure and lighting settings
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # Enable auto exposure
        cap.set(cv2.CAP_PROP_EXPOSURE, -1)         # Auto exposure
        cap.set(cv2.CAP_PROP_GAIN, 0)              # Default gain
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.5)      # Default brightness
        cap.set(cv2.CAP_PROP_CONTRAST, 0.5)        # Default contrast
        
        logger.info("Camera settings reset to defaults:")
        logger.info(f"  Width: {cap.get(cv2.CAP_PROP_FRAME_WIDTH)}")
        logger.info(f"  Height: {cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}")
        logger.info(f"  FPS: {cap.get(cv2.CAP_PROP_FPS)}")
        logger.info(f"  Auto Exposure: {cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)}")
        logger.info(f"  Exposure: {cap.get(cv2.CAP_PROP_EXPOSURE)}")
        logger.info(f"  Gain: {cap.get(cv2.CAP_PROP_GAIN)}")
        logger.info(f"  Brightness: {cap.get(cv2.CAP_PROP_BRIGHTNESS)}")
        logger.info(f"  Contrast: {cap.get(cv2.CAP_PROP_CONTRAST)}")
        
        cap.release()
        logger.info("Camera settings reset successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to reset camera settings: {e}")
        return False

def test_camera(camera_id=0, duration=5):
    """
    Test camera with current settings.
    
    Args:
        camera_id: Camera ID to test
        duration: Test duration in seconds
    """
    try:
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            logger.error(f"Could not open camera {camera_id}")
            return False
        
        logger.info(f"Testing camera {camera_id} for {duration} seconds...")
        logger.info("Press 'q' to quit early")
        
        import time
        start_time = time.time()
        
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                logger.error("Failed to read frame")
                break
            
            cv2.imshow(f"Camera {camera_id} Test", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Camera test completed")
        return True
        
    except Exception as e:
        logger.error(f"Camera test failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Reset camera settings to defaults')
    parser.add_argument('--camera-id', type=int, default=0,
                       help='Camera ID to reset (default: 0)')
    parser.add_argument('--show-current', action='store_true',
                       help='Show current settings before reset')
    parser.add_argument('--test', action='store_true',
                       help='Test camera after reset')
    parser.add_argument('--test-only', action='store_true',
                       help='Only test camera, do not reset')
    
    args = parser.parse_args()
    
    if args.test_only:
        test_camera(args.camera_id)
    else:
        success = reset_camera_settings(args.camera_id, args.show_current)
        
        if success and args.test:
            test_camera(args.camera_id)

if __name__ == "__main__":
    main()
