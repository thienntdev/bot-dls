#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image processing utilities for DLS Auto Bot
Handles screenshot capture, image analysis, and game state detection
"""

import cv2
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import logging

from utils.logger import get_logger

class ImageProcessor:
    """Handles image processing and analysis for game state detection"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger(__name__)
        
        # Image processing settings
        self.screenshot_interval = config.get('game', {}).get('screenshot_interval', 0.5)
        self.game_resolution = config.get('game', {}).get('game_resolution', (1920, 1080))
        
        # Template matching settings
        self.template_dir = Path(__file__).parent.parent / 'assets' / 'templates'
        self.template_dir.mkdir(exist_ok=True)
        
        # Cached templates
        self.templates = {}
        self.last_screenshot = None
        self.last_screenshot_time = 0
        
        # Image processing parameters
        self.template_threshold = 0.8
        self.contour_min_area = 100
        
        self.logger.info("Image Processor initialized")
    
    def capture_screenshot(self, emulator_window) -> Optional[np.ndarray]:
        """Capture screenshot from emulator window"""
        try:
            current_time = time.time()
            
            # Check if enough time has passed since last screenshot
            if (current_time - self.last_screenshot_time) < self.screenshot_interval:
                return self.last_screenshot
            
            # Capture screenshot (this would be implemented based on emulator type)
            screenshot = self._capture_window_screenshot(emulator_window)
            
            if screenshot is not None:
                self.last_screenshot = screenshot
                self.last_screenshot_time = current_time
                
                # Save screenshot if debugging is enabled
                if self.config.get('dev', {}).get('save_screenshots', False):
                    self._save_screenshot(screenshot)
            
            return screenshot
            
        except Exception as e:
            self.logger.error(f"Error capturing screenshot: {e}")
            return None
    
    def _capture_window_screenshot(self, emulator_window) -> Optional[np.ndarray]:
        """Capture screenshot from specific emulator window"""
        try:
            # This is a placeholder - actual implementation would depend on emulator type
            # For now, return a dummy image for testing
            dummy_image = np.zeros((self.game_resolution[1], self.game_resolution[0], 3), dtype=np.uint8)
            return dummy_image
            
        except Exception as e:
            self.logger.error(f"Error capturing window screenshot: {e}")
            return None
    
    def _save_screenshot(self, screenshot: np.ndarray):
        """Save screenshot for debugging"""
        try:
            timestamp = int(time.time())
            filename = f"screenshot_{timestamp}.png"
            filepath = Path(__file__).parent.parent / 'screenshots' / filename
            
            filepath.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(filepath), screenshot)
            
        except Exception as e:
            self.logger.error(f"Error saving screenshot: {e}")
    
    def detect_game_state(self, screenshot: np.ndarray) -> Dict[str, Any]:
        """Detect current game state from screenshot"""
        try:
            if screenshot is None:
                return {'state': 'unknown', 'confidence': 0.0}
            
            # Analyze screenshot to determine game state
            state_info = {
                'state': 'unknown',
                'confidence': 0.0,
                'details': {}
            }
            
            # Check for main menu
            if self._detect_main_menu(screenshot):
                state_info['state'] = 'main_menu'
                state_info['confidence'] = 0.9
            
            # Check for in-game
            elif self._detect_in_game(screenshot):
                state_info['state'] = 'in_game'
                state_info['confidence'] = 0.8
                
                # Get additional game details
                game_details = self._analyze_game_situation(screenshot)
                state_info['details'] = game_details
            
            # Check for ad popup
            elif self._detect_ad_popup(screenshot):
                state_info['state'] = 'ad_popup'
                state_info['confidence'] = 0.95
            
            # Check for loading screen
            elif self._detect_loading_screen(screenshot):
                state_info['state'] = 'loading'
                state_info['confidence'] = 0.85
            
            # Check for match result
            elif self._detect_match_result(screenshot):
                state_info['state'] = 'match_result'
                state_info['confidence'] = 0.9
            
            return state_info
            
        except Exception as e:
            self.logger.error(f"Error detecting game state: {e}")
            return {'state': 'error', 'confidence': 0.0, 'error': str(e)}
    
    def _detect_main_menu(self, screenshot: np.ndarray) -> bool:
        """Detect if screenshot shows main menu"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            # Look for characteristic main menu elements
            # This would use template matching or feature detection
            
            # For now, return False as placeholder
            return False
            
        except Exception as e:
            self.logger.error(f"Error detecting main menu: {e}")
            return False
    
    def _detect_in_game(self, screenshot: np.ndarray) -> bool:
        """Detect if screenshot shows in-game play"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            # Look for characteristic in-game elements
            # This would use template matching or feature detection
            
            # For now, return False as placeholder
            return False
            
        except Exception as e:
            self.logger.error(f"Error detecting in-game: {e}")
            return False
    
    def _detect_ad_popup(self, screenshot: np.ndarray) -> bool:
        """Detect if screenshot shows advertisement popup"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            # Look for characteristic ad elements
            # This would use template matching or feature detection
            
            # For now, return False as placeholder
            return False
            
        except Exception as e:
            self.logger.error(f"Error detecting ad popup: {e}")
            return False
    
    def _detect_loading_screen(self, screenshot: np.ndarray) -> bool:
        """Detect if screenshot shows loading screen"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            # Look for characteristic loading elements
            # This would use template matching or feature detection
            
            # For now, return False as placeholder
            return False
            
        except Exception as e:
            self.logger.error(f"Error detecting loading screen: {e}")
            return False
    
    def _detect_match_result(self, screenshot: np.ndarray) -> bool:
        """Detect if screenshot shows match result screen"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            # Look for characteristic result elements
            # This would use template matching or feature detection
            
            # For now, return False as placeholder
            return False
            
        except Exception as e:
            self.logger.error(f"Error detecting match result: {e}")
            return False
    
    def _analyze_game_situation(self, screenshot: np.ndarray) -> Dict[str, Any]:
        """Analyze current game situation"""
        try:
            game_details = {
                'ball_position': None,
                'player_positions': [],
                'score': None,
                'time': None,
                'possession': None,
                'field_side': None
            }
            
            # Analyze ball position
            ball_pos = self._detect_ball_position(screenshot)
            if ball_pos:
                game_details['ball_position'] = ball_pos
            
            # Analyze player positions
            player_positions = self._detect_player_positions(screenshot)
            if player_positions:
                game_details['player_positions'] = player_positions
            
            # Analyze score
            score = self._detect_score(screenshot)
            if score:
                game_details['score'] = score
            
            # Analyze time
            time_info = self._detect_time(screenshot)
            if time_info:
                game_details['time'] = time_info
            
            # Analyze possession
            possession = self._detect_possession(screenshot)
            if possession:
                game_details['possession'] = possession
            
            # Analyze field side
            field_side = self._detect_field_side(screenshot)
            if field_side:
                game_details['field_side'] = field_side
            
            return game_details
            
        except Exception as e:
            self.logger.error(f"Error analyzing game situation: {e}")
            return {}
    
    def _detect_ball_position(self, screenshot: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect ball position in screenshot"""
        try:
            # Convert to HSV color space for better ball detection
            hsv = cv2.cvtColor(screenshot, cv2.COLOR_BGR2HSV)
            
            # Define ball color range (white/light colored ball)
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([180, 30, 255])
            
            # Create mask for ball color
            mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Filter contours by area and shape
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > self.contour_min_area:
                    # Check if contour is roughly circular (ball-like)
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        if circularity > 0.7:  # Threshold for circularity
                            # Get center of contour
                            M = cv2.moments(contour)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                return (cx, cy)
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error detecting ball position: {e}")
            return None
    
    def _detect_player_positions(self, screenshot: np.ndarray) -> List[Tuple[int, int]]:
        """Detect player positions in screenshot"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            # Apply edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            player_positions = []
            
            # Filter contours by area and shape for player detection
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > self.contour_min_area * 2:  # Players are larger than ball
                    # Get center of contour
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        player_positions.append((cx, cy))
            
            return player_positions
            
        except Exception as e:
            self.logger.error(f"Error detecting player positions: {e}")
            return []
    
    def _detect_score(self, screenshot: np.ndarray) -> Optional[Dict[str, int]]:
        """Detect score from screenshot"""
        try:
            # This would use OCR to read score numbers
            # For now, return None as placeholder
            return None
            
        except Exception as e:
            self.logger.error(f"Error detecting score: {e}")
            return None
    
    def _detect_time(self, screenshot: np.ndarray) -> Optional[str]:
        """Detect game time from screenshot"""
        try:
            # This would use OCR to read time display
            # For now, return None as placeholder
            return None
            
        except Exception as e:
            self.logger.error(f"Error detecting time: {e}")
            return None
    
    def _detect_possession(self, screenshot: np.ndarray) -> Optional[str]:
        """Detect ball possession from screenshot"""
        try:
            # This would analyze ball position relative to players
            # For now, return None as placeholder
            return None
            
        except Exception as e:
            self.logger.error(f"Error detecting possession: {e}")
            return None
    
    def _detect_field_side(self, screenshot: np.ndarray) -> Optional[str]:
        """Detect which side of field we're on"""
        try:
            # This would analyze field markings and camera angle
            # For now, return None as placeholder
            return None
            
        except Exception as e:
            self.logger.error(f"Error detecting field side: {e}")
            return None
    
    def template_match(self, screenshot: np.ndarray, template_name: str) -> Optional[Tuple[int, int, float]]:
        """Match template against screenshot"""
        try:
            # Load template if not cached
            if template_name not in self.templates:
                template_path = self.template_dir / f"{template_name}.png"
                if template_path.exists():
                    template = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
                    self.templates[template_name] = template
                else:
                    self.logger.warning(f"Template not found: {template_name}")
                    return None
            
            template = self.templates[template_name]
            
            # Perform template matching
            result = cv2.matchTemplate(screenshot, template, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            
            # Check if match is above threshold
            if max_val >= self.template_threshold:
                # Get center of matched region
                h, w = template.shape[:2]
                center_x = max_loc[0] + w // 2
                center_y = max_loc[1] + h // 2
                
                return (center_x, center_y, max_val)
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error in template matching: {e}")
            return None
    
    def find_text_regions(self, screenshot: np.ndarray) -> List[Dict[str, Any]]:
        """Find regions that might contain text"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            # Apply threshold to get binary image
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            text_regions = []
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 100:  # Filter small contours
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Check if region has text-like characteristics
                    aspect_ratio = w / h if h > 0 else 0
                    if 0.1 < aspect_ratio < 10:  # Reasonable text aspect ratio
                        text_regions.append({
                            'x': x, 'y': y, 'width': w, 'height': h,
                            'area': area, 'aspect_ratio': aspect_ratio
                        })
            
            return text_regions
            
        except Exception as e:
            self.logger.error(f"Error finding text regions: {e}")
            return []
    
    def get_image_statistics(self, screenshot: np.ndarray) -> Dict[str, Any]:
        """Get basic statistics about the image"""
        try:
            if screenshot is None:
                return {}
            
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
            
            stats = {
                'width': screenshot.shape[1],
                'height': screenshot.shape[0],
                'channels': screenshot.shape[2] if len(screenshot.shape) > 2 else 1,
                'mean_brightness': np.mean(gray),
                'std_brightness': np.std(gray),
                'min_brightness': np.min(gray),
                'max_brightness': np.max(gray),
                'histogram': cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten().tolist()
            }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error getting image statistics: {e}")
            return {}
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            # Clear cached templates
            self.templates.clear()
            
            # Clear cached screenshot
            self.last_screenshot = None
            
            self.logger.info("Image Processor cleaned up")
            
        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}") 