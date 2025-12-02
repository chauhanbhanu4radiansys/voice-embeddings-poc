#!/usr/bin/env python3
"""
Green Screen Removal Service
Core processing logic for green screen removal
"""

import cv2
import numpy as np
import os
import uuid
import subprocess
import ffmpeg
import tempfile
import logging
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GreenScreenProcessor:
    def __init__(self):
        # HSV color range for green screen detection
        # Balanced approach: detect green screens but avoid natural greens
        self.lower_green = np.array([40, 80, 80])   # Moderate saturation to target artificial greens
        self.upper_green = np.array([80, 255, 255]) # Standard green screen range
        
    def detect_green_background(self, frame):
        """Detect green screen background with balanced precision"""
        # Convert BGR to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create initial mask for green color
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
        # Simple texture filtering to reduce false positives on natural objects
        # Calculate local variance to identify uniform areas (green screens are more uniform)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kernel = np.ones((7, 7), np.float32) / 49  # Smaller kernel for balance
        mean = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        sqr_mean = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        variance = sqr_mean - mean**2
        
        # Create mask for relatively uniform areas (less strict than before)
        # Green screens typically have variance < 200, natural objects > 300
        uniform_mask = variance < 250  # Balanced threshold
        
        # Combine green color mask with uniform texture mask
        combined_mask = mask.astype(bool) & uniform_mask
        mask = combined_mask.astype(np.uint8) * 255
        
        # Apply morphological operations to clean up the mask
        kernel_small = np.ones((2, 2), np.uint8)
        kernel_medium = np.ones((4, 4), np.uint8)
        
        # Remove small noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill small gaps in the background
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_medium)
        
        # Apply median filter to reduce noise while preserving edges
        mask = cv2.medianBlur(mask, 3)
        
        # Enhanced edge detection using Canny (similar to background remover)
        # Convert frame to grayscale for edge detection
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Canny edge detection to identify edges in the original frame
        # This helps refine the mask edges to match actual object boundaries
        edges = cv2.Canny(gray_frame, 50, 150)
        
        # Dilate edges slightly to create an edge zone
        edge_kernel = np.ones((3, 3), np.uint8)
        edges_dilated = cv2.dilate(edges, edge_kernel, iterations=1)
        
        # Refine mask edges using Canny edge information
        # Where Canny detects edges, ensure mask follows those edges more precisely
        # Create a refined mask that respects detected edges
        edge_refined_mask = mask.copy()
        
        # In edge zones, use a more conservative mask (slightly erode to follow edges better)
        edge_zone = edges_dilated > 0
        if np.any(edge_zone):
            # Slightly erode mask in edge zones to follow detected edges more precisely
            kernel_erode = np.ones((2, 2), np.uint8)
            eroded_in_edges = cv2.erode(mask, kernel_erode, iterations=1)
            edge_refined_mask[edge_zone] = eroded_in_edges[edge_zone]
        
        # Apply edge feathering for smoother transitions (similar to background remover)
        # First, a slight Gaussian blur
        mask = cv2.GaussianBlur(edge_refined_mask, (3, 3), 0)
        
        # Add additional feathering by creating a gradient at edges
        # Distance transform to find edge distances
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        
        # Create feathered edges (soften the mask near boundaries)
        # Use adaptive feathering based on edge strength
        feather_radius = 3
        
        # Enhanced feathering: use distance transform with edge-aware smoothing
        feathered_mask = np.clip(dist_transform / feather_radius, 0, 1) * 255
        feathered_mask = feathered_mask.astype(np.uint8)
        
        # Apply additional edge-aware smoothing
        # Use bilateral filter for edge-preserving smoothing (similar to guided filter concept)
        mask_float = mask.astype(np.float32) / 255.0
        mask_smooth = cv2.bilateralFilter((mask_float * 255).astype(np.uint8), 5, 50, 50)
        
        # Combine feathered mask with edge-aware smoothed mask
        mask = cv2.max(feathered_mask, mask_smooth)
        
        # Final edge refinement: ensure smooth transitions
        mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
        
        return mask
    
    def remove_green_spill(self, frame, mask):
        """Remove green color spill/outlining from the subject - aggressive version with Canny edge detection"""
        # Enhanced edge detection using Canny (similar to background remover)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        canny_edges = cv2.Canny(gray_frame, 50, 150)
        
        # Dilate Canny edges to create edge zones
        edge_kernel = np.ones((3, 3), np.uint8)
        canny_edges_dilated = cv2.dilate(canny_edges, edge_kernel, iterations=2)
        
        # Create multiple edge detection zones for thorough spill removal
        kernel_tiny = np.ones((2, 2), np.uint8)
        kernel_small = np.ones((4, 4), np.uint8)
        kernel_large = np.ones((10, 10), np.uint8)
        
        # Create even wider edge zones to catch more spill
        dilated_mask_tiny = cv2.dilate(mask, kernel_tiny, iterations=3)
        dilated_mask_small = cv2.dilate(mask, kernel_small, iterations=2)
        dilated_mask_large = cv2.dilate(mask, kernel_large, iterations=1)
        
        # Multiple edge zones: immediate edges, medium spill, and wide spill areas
        edge_mask_tight = dilated_mask_tiny - mask
        edge_mask_medium = dilated_mask_small - dilated_mask_tiny
        edge_mask_wide = dilated_mask_large - dilated_mask_small
        
        # Combine mask-based edge zones with Canny-detected edges for better edge detection
        # Prioritize Canny edges where they overlap with mask edges
        edge_mask_tight = np.maximum(edge_mask_tight, (canny_edges_dilated > 0).astype(np.uint8) * 255 * (mask == 0).astype(np.uint8))
        edge_mask_medium = np.maximum(edge_mask_medium, (canny_edges_dilated > 0).astype(np.uint8) * 255 * (dilated_mask_tiny == 0).astype(np.uint8))
        edge_mask_wide = np.maximum(edge_mask_wide, (canny_edges_dilated > 0).astype(np.uint8) * 255 * (dilated_mask_small == 0).astype(np.uint8))
        
        # Work in multiple color spaces for better spill removal
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        bgr = frame.copy()
        
        # Method 1: HSV-based green spill removal (more aggressive)
        hue = hsv[:, :, 0]
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        
        # Target greenish hues in edge areas (wider range and more aggressive)
        green_hue_mask_tight = (hue >= 30) & (hue <= 90) & (edge_mask_tight > 0)
        green_hue_mask_medium = (hue >= 35) & (hue <= 85) & (edge_mask_medium > 0)
        green_hue_mask_wide = (hue >= 40) & (hue <= 80) & (edge_mask_wide > 0)
        
        # Extremely aggressive saturation reduction for different zones
        saturation[green_hue_mask_tight] = saturation[green_hue_mask_tight] * 0.02   # Almost completely desaturated
        saturation[green_hue_mask_medium] = saturation[green_hue_mask_medium] * 0.1  # Very desaturated
        saturation[green_hue_mask_wide] = saturation[green_hue_mask_wide] * 0.3      # Moderately desaturated
        
        # Method 2: Direct BGR green channel suppression
        b, g, r = cv2.split(bgr)
        
        # Suppress green channel in edge areas - more aggressive
        green_suppress_mask = (edge_mask_tight > 0) | (edge_mask_wide > 0)
        
        # For tight edges: extremely aggressive green suppression
        tight_mask = (edge_mask_tight > 0)
        if np.any(tight_mask):
            avg_br = (b[tight_mask].astype(np.float32) + r[tight_mask].astype(np.float32)) / 2
            g[tight_mask] = np.minimum(g[tight_mask], avg_br * 0.6).astype(np.uint8)
        
        # For medium edges: aggressive suppression
        medium_mask = (edge_mask_medium > 0) & ~tight_mask
        if np.any(medium_mask):
            avg_br = (b[medium_mask].astype(np.float32) + r[medium_mask].astype(np.float32)) / 2
            g[medium_mask] = np.minimum(g[medium_mask], avg_br * 0.8).astype(np.uint8)
        
        # For wide edges: moderate suppression
        wide_mask = (edge_mask_wide > 0) & ~tight_mask & ~medium_mask
        if np.any(wide_mask):
            avg_br = (b[wide_mask].astype(np.float32) + r[wide_mask].astype(np.float32)) / 2
            g[wide_mask] = np.minimum(g[wide_mask], avg_br * 0.9).astype(np.uint8)
        
        # Method 3: LAB color space correction (removes green cast)
        l, a, b_lab = cv2.split(lab)
        
        # In LAB, green tints have negative 'a' values
        # Push 'a' towards neutral (128) in edge areas - extremely aggressive
        green_cast_mask_tight = (a < 128) & (edge_mask_tight > 0)
        green_cast_mask_medium = (a < 125) & (edge_mask_medium > 0)
        green_cast_mask_wide = (a < 120) & (edge_mask_wide > 0)
        
        # Extremely aggressive correction for tight edges
        a[green_cast_mask_tight] = np.clip(a[green_cast_mask_tight] + 35, 0, 255)
        # Very aggressive correction for medium edges
        a[green_cast_mask_medium] = np.clip(a[green_cast_mask_medium] + 25, 0, 255)
        # Moderate correction for wide edges
        a[green_cast_mask_wide] = np.clip(a[green_cast_mask_wide] + 15, 0, 255)
        
        # Combine all corrections
        hsv_corrected = cv2.merge([hue, saturation, value])
        bgr_corrected = cv2.merge([b, g, r])
        lab_corrected = cv2.merge([l, a, b_lab])
        
        # Convert back to BGR
        frame_hsv = cv2.cvtColor(hsv_corrected, cv2.COLOR_HSV2BGR)
        frame_lab = cv2.cvtColor(lab_corrected, cv2.COLOR_LAB2BGR)
        
        # Blend the corrections (weighted average)
        alpha = 0.5  # Weight for HSV correction
        beta = 0.3   # Weight for BGR correction  
        gamma = 0.2  # Weight for LAB correction
        
        result = (alpha * frame_hsv + beta * bgr_corrected + gamma * frame_lab).astype(np.uint8)
        
        return result
    
    def has_green_screen(self, video_path):
        """Check if video has green screen background"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
            
        cap = cv2.VideoCapture(video_path)
        
        # Sample a few frames to check for green background
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_frames = min(10, frame_count)  # Sample up to 10 frames
        
        green_pixels_threshold = 0.1  # At least 10% of pixels should be green
        frames_with_green = 0
        
        logger.info(f"Analyzing {sample_frames} frames for green screen detection...")
        
        for i in range(sample_frames):
            # Jump to different parts of the video
            frame_pos = int((i * frame_count) / sample_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
            
            ret, frame = cap.read()
            if not ret:
                break
                
            mask = self.detect_green_background(frame)
            green_ratio = np.sum(mask > 0) / (mask.shape[0] * mask.shape[1])
            
            logger.info(f"Frame {i+1}: {green_ratio:.2%} green pixels")
            
            if green_ratio > green_pixels_threshold:
                frames_with_green += 1
        
        cap.release()
        
        # Process if at least 1 frame has green background (even if just 1 frame)
        has_green = frames_with_green >= 1
        logger.info(f"Green screen detected: {has_green} ({frames_with_green}/{sample_frames} frames)")
        return has_green
    
    def get_video_info(self, video_path):
        """Get video information using FFmpeg"""
        try:
            probe = ffmpeg.probe(video_path)
            video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)
            audio_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'audio'), None)
            
            info = {
                'width': int(video_stream['width']),
                'height': int(video_stream['height']),
                'fps': eval(video_stream['r_frame_rate']),
                'duration': float(video_stream['duration']),
                'has_audio': audio_stream is not None
            }
            
            logger.info(f"Video Info: {info['width']}x{info['height']} @ {info['fps']:.1f}fps, Duration: {info['duration']:.1f}s, Audio: {info['has_audio']}")
            return info
            
        except Exception as e:
            raise ValueError(f"Could not get video info: {str(e)}")
    
    def process_video(self, input_path, output_path, background_color=None, background_image=None, background_video=None, use_refinement=False):
        """Remove green screen and replace with color, image, or video using FFmpeg"""
        
        logger.info(f"Processing video: {input_path}")
        
        # Check if input file exists
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")
        
        # Get video information
        video_info = self.get_video_info(input_path)
        width = video_info['width']
        height = video_info['height']
        fps = video_info['fps']
        has_audio = video_info['has_audio']
        
        # Load video for frame processing
        cap = cv2.VideoCapture(input_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Prepare background
        bg_video_cap = None
        bg_img = None
        
        if background_video:
            logger.info(f"Loading background video: {background_video}")
            if not os.path.exists(background_video):
                raise FileNotFoundError(f"Background video not found: {background_video}")
            bg_video_cap = cv2.VideoCapture(background_video)
            bg_video_fps = bg_video_cap.get(cv2.CAP_PROP_FPS)
            bg_video_frame_count = int(bg_video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            logger.info(f"Background video: {bg_video_frame_count} frames @ {bg_video_fps} fps")
            
        elif background_image:
            logger.info(f"Loading background image: {background_image}")
            # Load background image
            if not os.path.exists(background_image):
                raise FileNotFoundError(f"Background image not found: {background_image}")
            
            bg_img = cv2.imread(background_image)
            if bg_img is None:
                raise ValueError("Could not load background image")
            
            # Resize background to match video dimensions
            bg_img = cv2.resize(bg_img, (width, height))
            
        elif background_color:
            logger.info(f"Using background color: {background_color}")
            # Create solid color background
            if isinstance(background_color, str) and background_color.startswith('#'):
                # Convert hex to RGB then to BGR
                hex_color = background_color.lstrip('#')
                rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
                bgr_color = (rgb[2], rgb[1], rgb[0])  # Convert RGB to BGR
            elif isinstance(background_color, str) and ',' in background_color:
                # Handle comma-separated RGB values like "255,0,0"
                rgb = tuple(int(x.strip()) for x in background_color.split(','))
                bgr_color = (rgb[2], rgb[1], rgb[0])  # Convert RGB to BGR
            elif isinstance(background_color, (list, tuple)) and len(background_color) == 3:
                bgr_color = tuple(background_color)
            else:
                bgr_color = (255, 255, 255)  # Default to white if invalid
                
            bg_img = np.full((height, width, 3), bgr_color, dtype=np.uint8)
            
        else:
            logger.info("Using default white background")
            # Default white background
            bg_img = np.full((height, width, 3), (255, 255, 255), dtype=np.uint8)
        
        # Create temporary video file for processed frames (no audio)
        temp_video_path = f"/tmp/temp_processed_{uuid.uuid4().hex}.mp4"
        
        logger.info(f"Processing {total_frames} frames...")
        
        # Use FFmpeg to create video writer
        process = (
            ffmpeg
            .input('pipe:', format='rawvideo', pix_fmt='bgr24', s=f'{width}x{height}', r=fps)
            .output(temp_video_path, pix_fmt='yuv420p', vcodec='libx264', r=fps)
            .overwrite_output()
            .run_async(pipe_stdin=True)
        )
        
        frame_count = 0
        bg_video_frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Get background frame (static for color/image, dynamic for video)
                if bg_video_cap is not None:
                    # Get frame from background video (pre-trimmed to exact duration)
                    bg_ret, bg_frame = bg_video_cap.read()
                    if not bg_ret:
                        # Video ended - fallback: loop if shorter than expected
                        bg_video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        bg_ret, bg_frame = bg_video_cap.read()
                    if bg_ret:
                        bg_frame = cv2.resize(bg_frame, (width, height))
                        current_bg = bg_frame
                    else:
                        current_bg = bg_img
                else:
                    current_bg = bg_img
                
                # Detect green screen
                mask = self.detect_green_background(frame)
                
                # Create inverse mask for foreground
                mask_inv = cv2.bitwise_not(mask)
                
                # Convert masks to 3-channel
                mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
                mask_inv_3ch = cv2.cvtColor(mask_inv, cv2.COLOR_GRAY2BGR) / 255.0
                
                # Remove green spill from the original frame before compositing
                frame_despilled = self.remove_green_spill(frame, mask)
                
                # Apply masks
                foreground = frame_despilled * mask_inv_3ch
                background = current_bg * mask_3ch
                
                # Combine foreground and background
                result = foreground + background
                result = np.clip(result, 0, 255).astype(np.uint8)
                
                # Write frame to FFmpeg process
                process.stdin.write(result.tobytes())
                frame_count += 1
                bg_video_frame_idx += 1
                
                # Progress indicator
                if frame_count % 30 == 0:  # Every 30 frames
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")
            
            # Close the process
            process.stdin.close()
            process.wait()
            
        except Exception as e:
            process.kill()
            raise e
        finally:
            cap.release()
            if bg_video_cap is not None:
                bg_video_cap.release()
        
        logger.info(f"Frame processing completed: {frame_count} frames processed")
        
        # Combine processed video with original audio using FFmpeg
        if has_audio:
            logger.info("Adding original audio...")
            try:
                # Create final output with audio
                (
                    ffmpeg
                    .output(
                        ffmpeg.input(temp_video_path),
                        ffmpeg.input(input_path).audio,
                        output_path,
                        vcodec='copy',
                        acodec='aac',
                        strict='experimental'
                    )
                    .overwrite_output()
                    .run(quiet=True)
                )
            except Exception as e:
                logger.warning(f"Audio processing failed, saving without audio: {e}")
                # Fallback: copy without audio
                os.rename(temp_video_path, output_path)
                temp_video_path = None  # Prevent cleanup
        else:
            # No audio, just move the processed video
            os.rename(temp_video_path, output_path)
            temp_video_path = None  # Prevent cleanup
        
        # Clean up temp file
        if temp_video_path and os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        
        logger.info(f"Video processing completed! Output saved to: {output_path}")
        return output_path


def process_greenscreen_removal(bucket, inFilePath, outFilePath, background_color=None, background_image_path=None, background_video_path=None, startTime=None, duration=None):
    """
    Main processing function for green screen removal
    """
    from .helper import upload, download, download_with_range
    import shutil
    
    local_input_path = None
    local_output_path = None
    local_bg_image = None
    local_bg_video = None
    
    try:
        # Initialize green screen detector (for quick check only)
        detector = GreenScreenProcessor()
        
        # Download input video from S3 (with chunking support if startTime/duration provided)
        local_input_path = f'/tmp/input_video_{uuid.uuid4().hex}.mp4'
        if startTime is not None and duration is not None:
            logger.info(f"Downloading video chunk: {startTime}s-{float(startTime) + float(duration)}s")
            download_with_range(bucket, inFilePath, local_input_path, startTime, duration)
        else:
            download(bucket, inFilePath, local_input_path)
        
        # Download background attachments if provided
        if background_image_path:
            # Check if it's already a local file path
            if background_image_path.startswith('/tmp') or os.path.isabs(background_image_path):
                # Already a local file, use it directly
                local_bg_image = background_image_path
            else:
                # S3 path, download it
                local_bg_image = f'/tmp/background_image_{uuid.uuid4().hex}.jpg'
                download(bucket, background_image_path, local_bg_image)
        
        if background_video_path:
            # Check if it's already a local file path (starts with /tmp or is absolute path)
            if background_video_path.startswith('/tmp') or os.path.isabs(background_video_path):
                # Already a local file, use it directly
                local_bg_video = background_video_path
            else:
                # S3 path, download it
                local_bg_video = f'/tmp/background_video_{uuid.uuid4().hex}.mp4'
                download(bucket, background_video_path, local_bg_video)
        
        # Check for green screen - if none detected, return same video instantly
        has_green = detector.has_green_screen(local_input_path)
        if not has_green:
            logger.warning("No green screen detected in video. Returning original video without processing.")
            # Simply copy input to output and upload
            local_output_path = f'/tmp/output_video_{uuid.uuid4().hex}.mp4'
            shutil.copy(local_input_path, local_output_path)
            upload(bucket, local_output_path, outFilePath)
            
            # Clean up local files
            for file_path in [local_input_path, local_output_path, local_bg_image, local_bg_video]:
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)
            
            return True, "No green screen detected - returned original video"
        
        # Process the video using traditional OpenCV method
        logger.info("Processing green screen removal using traditional method")
        processor = GreenScreenProcessor()
        local_output_path = f'/tmp/output_video_{uuid.uuid4().hex}.mp4'
        processor.process_video(
            input_path=local_input_path,
            output_path=local_output_path,
            background_color=background_color,
            background_image=local_bg_image,
            background_video=local_bg_video,
            use_refinement=False
        )
        
        # Upload processed video to S3
        upload(bucket, local_output_path, outFilePath)
        
        # Clean up local files
        for file_path in [local_input_path, local_output_path, local_bg_image, local_bg_video]:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
        
        return True, "Green screen removal completed successfully"
        
    except Exception as e:
        error_msg = f"Green screen removal failed: {str(e)}"
        logger.error(error_msg)
        import traceback
        logger.error(traceback.format_exc())
        # Clean up on error
        for file_path in [local_input_path, local_output_path, local_bg_image, local_bg_video]:
            if file_path and os.path.exists(file_path):
                try:
                    os.remove(file_path)
                except:
                    pass
        return False, error_msg

