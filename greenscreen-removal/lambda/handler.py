import os
import json
import time
import sys
import shutil
import uuid
import subprocess

# Add parent directory to path to access src module
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.notify import notify
from src.service import process_greenscreen_removal
from src.helper import validate_event_data, cleanup_tmp_directory
from src.storyblocks import (
    search_image_storyblocks, 
    search_video_storyblocks, 
    download_storyblocks_asset,
    get_image_download_url_storyblocks,
    get_video_download_url_storyblocks,
    analyze_prompt_with_openai
)
import boto3

def upload(bucket, inpath, outpath, content_type='video/mp4'):
    s3 = boto3.client('s3')
    s3.upload_file(inpath, bucket, outpath, ExtraArgs={'ContentType': content_type, 'CacheControl': 'no-cache'})

def download(bucket, inpath, outpath):
    s3 = boto3.client('s3')
    s3.download_file(bucket, inpath, outpath)

def cleanup_temp_files(*file_paths):
    """Clean up temporary files"""
    for file_path in file_paths:
        try:
            if file_path and os.path.exists(file_path):
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
                print(f"✓ Cleaned up temporary file: {file_path}")
        except Exception as e:
            print(f"⚠ Warning: Could not clean up {file_path}: {e}")

def trim_background_video(bucket, bg_video_path, bg_start_time, bg_duration, source_duration, output_path):
    """
    Trim background video to the exact portion needed for greenscreen removal.
    Uses FFmpeg to trim the video - cv2.VideoCapture will read frames sequentially.
    
    Args:
        bucket: S3 bucket name
        bg_video_path: S3 path to background video
        bg_start_time: Start time in background video (modulo bg_duration for looping)
        bg_duration: Total duration of background video (for modulo calculation)
        source_duration: Duration needed for source video chunk
        output_path: Local path to save trimmed video
    """
    from src.helper import get_ffmpeg, get_video_duration
    
    # Download full background video first
    temp_bg_path = f'/tmp/background-video-full_{uuid.uuid4().hex}.mp4'
    download(bucket, bg_video_path, temp_bg_path)
    
    try:
        # Get actual background video duration
        actual_bg_duration = get_video_duration(temp_bg_path)
        if actual_bg_duration is None:
            actual_bg_duration = bg_duration
        
        # Calculate if we need looping
        end_time_needed = bg_start_time + source_duration
        
        # Determine if looping is needed
        needs_looping = False
        actual_start_time = bg_start_time
        
        if actual_bg_duration and end_time_needed <= actual_bg_duration:
            # Video is long enough - no looping needed
            actual_start_time = bg_start_time
        elif actual_bg_duration and bg_duration and bg_duration > 0:
            # Video is shorter - need to loop, apply modulo
            needs_looping = True
            actual_start_time = bg_start_time % bg_duration
        # else: use start_time directly (already set)
        
        # Build FFmpeg command
        cmd = [get_ffmpeg(), '-y']
        
        # Add -stream_loop if looping is needed
        if needs_looping:
            remaining_after_start = bg_duration - actual_start_time if bg_duration else 0
            if source_duration > remaining_after_start:
                additional_needed = source_duration - remaining_after_start
                loops_needed = int(additional_needed / bg_duration) + 1 if bg_duration > 0 else 0
                if loops_needed > 0:
                    cmd.extend(['-stream_loop', str(loops_needed)])
        
        # Trim video
        cmd.extend([
            '-i', temp_bg_path,
            '-ss', str(actual_start_time),
            '-t', str(source_duration),
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-crf', '23',
            '-c:a', 'aac',
            '-b:a', '128k',
            '-avoid_negative_ts', 'make_zero',
            output_path
        ])
        
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)
        
    finally:
        # Clean up temporary full video file
        try:
            if os.path.exists(temp_bg_path):
                os.remove(temp_bg_path)
        except Exception as e:
            print(f"⚠ Warning: Could not clean up temporary file: {e}")

def handler(event, context):
    """
    AWS Lambda handler function for green screen removal.
    Expects 'event' to be a dict with job parameters.
    """
    start_time = time.time()
    
    # Initialize variables for error handling
    id = None
    tenant = None
    sns_topic_arn = None
    greenScreenRemovalTaskId = None

    cleanup_tmp_directory()
    
    try:
        if isinstance(event, str):
            job = json.loads(event)
        else:
            job = event
        
        print(f"Received job input: {job}")
        
        id = job.get('id')
        bucket = job.get('bucket')
        tenant = job.get('tenant')
        sns_topic_arn = job.get('snsTopicArn')
        inFilePath = job.get('inFilePath')
        outFilePath = job.get('outFilePath')
        backgroundType = job.get('backgroundType')   # image, video, color
        backgroundColor = job.get('backgroundColor') 
        backgroundImage = job.get('backgroundImage')
        backgroundVideo = job.get('backgroundVideo')
        backgroundVideoStartTime = job.get('backgroundVideoStartTime')
        backgroundVideoDuration = job.get('backgroundVideoDuration')
        greenScreenRemovalTaskId = job.get('greenScreenRemovalTaskId')
        duration = job.get('duration')
        partNumber = job.get('partNumber')
        startTime = job.get('startTime')
        
        # New fields for Storyblocks background fetching
        prompt = job.get('prompt')  # Natural language prompt (analyzed with OpenAI)
        stockItemId = job.get('stockItemId')  # Specific Storyblocks item ID
        mode = job.get('mode', 'auto')  # 'image', 'video', or 'auto'

        is_local = os.environ.get('RUNTIME_ENVIRONMENT') == 'local'
        if is_local:
            print(f"Running in local mode")
        
        # Determine background paths based on backgroundType or prompt-based fetching
        background_image_path = None
        background_video_path = None
        storyblocks_temp_file = None
        
        # If prompt or stockItemId provided, fetch from Storyblocks
        if prompt or stockItemId:
            # Mode 2: StockItemId + Mode (direct download by ID)
            if stockItemId and mode:
                print(f"🎨 Storyblocks background fetching - Mode: Direct download by stockItemId")
                print(f"   Stock Item ID: {stockItemId}, Mode: {mode}")
                
                download_url = None
                file_ext = '.mp4' if mode == 'video' else '.jpg'
                
                if mode == 'image':
                    download_url = get_image_download_url_storyblocks(stockItemId)
                elif mode == 'video':
                    download_url = get_video_download_url_storyblocks(stockItemId)
                
                if download_url:
                    storyblocks_temp_file = f'/tmp/storyblocks_bg_{uuid.uuid4().hex}{file_ext}'
                    if download_storyblocks_asset(download_url, storyblocks_temp_file):
                        s3_bg_path = f'backgrounds/storyblocks_{uuid.uuid4().hex}{file_ext}'
                        content_type = 'video/mp4' if mode == 'video' else 'image/jpeg'
                        upload(bucket, storyblocks_temp_file, s3_bg_path, content_type=content_type)
                        
                        if mode == 'image':
                            background_image_path = s3_bg_path
                            backgroundType = 'image'
                        else:
                            background_video_path = s3_bg_path
                            backgroundType = 'video'
                        print(f"✓ Uploaded Storyblocks {mode} to S3: {s3_bg_path}")
                    else:
                        print(f"⚠ Failed to download Storyblocks asset")
                
                # Clean up
                if storyblocks_temp_file and os.path.exists(storyblocks_temp_file):
                    try:
                        os.remove(storyblocks_temp_file)
                    except Exception as e:
                        print(f"⚠ Warning: Could not clean up temporary file: {e}")
            
            # Mode 1: Prompt (analyze with OpenAI to get query + mode)
            elif prompt:
                print(f"🎨 Storyblocks background fetching - Mode: Prompt-based (OpenAI)")
                print(f"   Prompt: '{prompt}'")
                
                # Analyze prompt with OpenAI to get search query and mode
                generated_query, detected_mode = analyze_prompt_with_openai(prompt)
                
                # Use detected mode if mode is 'auto', otherwise use provided mode
                final_mode = detected_mode if mode == 'auto' else mode
                
                # Determine which asset type to fetch
                should_fetch_image = final_mode in ['image', 'auto']
                should_fetch_video = final_mode in ['video', 'auto']
                
                image_url = None
                video_url = None
                
                # Fetch image if requested
                if should_fetch_image:
                    image_url = search_image_storyblocks(generated_query)
                    if image_url:
                        print(f"✓ Found Storyblocks image, downloading...")
                        storyblocks_temp_file = f'/tmp/storyblocks_bg_{uuid.uuid4().hex}.jpg'
                        if download_storyblocks_asset(image_url, storyblocks_temp_file):
                            s3_bg_path = f'backgrounds/storyblocks_{uuid.uuid4().hex}.jpg'
                            upload(bucket, storyblocks_temp_file, s3_bg_path, content_type='image/jpeg')
                            background_image_path = s3_bg_path
                            backgroundType = 'image'
                            print(f"✓ Uploaded Storyblocks image to S3: {s3_bg_path}")
                        else:
                            print(f"⚠ Failed to download Storyblocks image")
                            image_url = None
                
                # Fetch video if image not found (in auto mode) or if video explicitly requested
                if (should_fetch_video and not image_url) or final_mode == 'video':
                    video_url = search_video_storyblocks(generated_query, duration)
                    if video_url:
                        print(f"✓ Found Storyblocks video, downloading...")
                        storyblocks_temp_file = f'/tmp/storyblocks_bg_{uuid.uuid4().hex}.mp4'
                        if download_storyblocks_asset(video_url, storyblocks_temp_file):
                            s3_bg_path = f'backgrounds/storyblocks_{uuid.uuid4().hex}.mp4'
                            upload(bucket, storyblocks_temp_file, s3_bg_path, content_type='video/mp4')
                            background_video_path = s3_bg_path
                            backgroundType = 'video'
                            print(f"✓ Uploaded Storyblocks video to S3: {s3_bg_path}")
                        else:
                            print(f"⚠ Failed to download Storyblocks video")
                
                # Clean up
                if storyblocks_temp_file and os.path.exists(storyblocks_temp_file):
                    try:
                        os.remove(storyblocks_temp_file)
                    except Exception as e:
                        print(f"⚠ Warning: Could not clean up temporary file: {e}")
            
            if not background_image_path and not background_video_path:
                print(f"⚠ Failed to fetch background from Storyblocks, falling back to default")
        
        # Standard background handling (if not using Storyblocks fetching, or if fetch failed)
        if (not prompt and not stockItemId) or (not background_image_path and not background_video_path):
            if backgroundType == 'image' and backgroundImage:
                background_image_path = backgroundImage
                background_video_path = None
            elif backgroundType == 'video' and backgroundVideo:
                background_video_path = backgroundVideo
                background_image_path = None
            else:
                # backgroundType == 'color' or None
                background_video_path = None
                background_image_path = None
        
        # Trim background video if needed (for chunking support)
        if backgroundType == 'video' and background_video_path and duration:
            # Calculate start time (use provided or fallback to chunk startTime)
            bg_start_time = backgroundVideoStartTime if backgroundVideoStartTime is not None else (startTime if startTime is not None else 0.0)
            
            # Trim background video to match source video duration
            trimmed_bg_path = f'/tmp/background-video-trimmed_{uuid.uuid4().hex}.mp4'
            trim_background_video(
                bucket=bucket,
                bg_video_path=background_video_path,
                bg_start_time=bg_start_time,
                bg_duration=backgroundVideoDuration,
                source_duration=duration,
                output_path=trimmed_bg_path
            )
            background_video_path = trimmed_bg_path  # Use trimmed video instead
        
        # Process green screen removal
        # Note: process_greenscreen_removal handles download, processing, upload, and cleanup internally
        success, message = process_greenscreen_removal(
            bucket=bucket,
            inFilePath=inFilePath,
            outFilePath=outFilePath,
            background_color=backgroundColor,
            background_image_path=background_image_path,
            background_video_path=background_video_path,
            startTime=startTime,
            duration=duration
        )

        if not success:
            raise Exception(message)

        end_time = time.time()
        print(f"Execution time: {end_time - start_time} seconds")

        notify(tenant=tenant, job_id=id, job_type='video.green-screen-removal.v2', success=True, data={'greenScreenRemovalTaskId': greenScreenRemovalTaskId, 'partNumber': partNumber}, sns_topic_arn=sns_topic_arn)

        return {
            'statusCode': 200,
            'body': json.dumps({ 'id': id, 'status': 'success' })
        }
        
    except Exception as e:
        print(f"Error in handler: {e}")
        if tenant and id and sns_topic_arn:
            notify(tenant=tenant, job_id=id, job_type='video.green-screen-removal.v2', success=False, data={'greenScreenRemovalTaskId': greenScreenRemovalTaskId}, sns_topic_arn=sns_topic_arn)
        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }
