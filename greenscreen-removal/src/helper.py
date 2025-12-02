import boto3
import json
import os
import shutil
import subprocess

def get_ffmpeg():
    """Get ffmpeg path based on environment"""
    # Check if ffmpeg is available in PATH
    try:
        result = subprocess.run(['which', 'ffmpeg'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except:
        pass
    
    # Check common locations
    common_paths = ['/usr/local/bin/ffmpeg', '/opt/ffmpeg', 'ffmpeg']
    for path in common_paths:
        if os.path.exists(path) or path == 'ffmpeg':
            try:
                subprocess.run([path, '-version'], capture_output=True, timeout=5, check=True)
                return path
            except:
                continue
    
    # Fallback to 'ffmpeg' (assumes it's in PATH)
    return 'ffmpeg'

def get_ffprobe():
    """Get ffprobe path based on environment"""
    # Check if ffprobe is available in PATH
    try:
        result = subprocess.run(['which', 'ffprobe'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except:
        pass
    
    # Check common locations
    common_paths = ['/usr/local/bin/ffprobe', '/opt/ffprobe', 'ffprobe']
    for path in common_paths:
        if os.path.exists(path) or path == 'ffprobe':
            try:
                subprocess.run([path, '-version'], capture_output=True, timeout=5, check=True)
                return path
            except:
                continue
    
    # Fallback to 'ffprobe' (assumes it's in PATH)
    return 'ffprobe'

def get_video_duration(video_path):
    """Get video duration in seconds using ffprobe."""
    try:
        # First try to get duration from format (most accurate)
        cmd = [
            get_ffprobe(),
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            duration = float(result.stdout.strip())
            return duration
        
        # Fallback: get duration from video stream
        cmd = [
            get_ffprobe(),
            '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            duration = float(result.stdout.strip())
            return duration
            
    except Exception as e:
        pass
    return None

def upload(bucket: str, inpath: str, outpath: str, content_type='video/mp4') -> None:
    """Upload file from local path to S3"""
    try:
        s3 = boto3.client('s3')
        s3.upload_file(inpath, bucket, outpath, ExtraArgs={'ContentType': content_type, 'CacheControl': 'no-cache'})
        print(f"Successfully uploaded {inpath} to s3://{bucket}/{outpath}")
    except Exception as e:
        print(f"Failed to upload file from {inpath} to {bucket}/{outpath}: {str(e)}")
        raise e
    
def download(bucket: str, inpath: str, outpath: str) -> None:
    """Download file from S3 to local path"""
    try:
        s3 = boto3.client('s3')
        s3.download_file(bucket, inpath, outpath)
        print(f"Successfully downloaded s3://{bucket}/{inpath} to {outpath}")
    except Exception as e:
        print(f"Failed to download file from {bucket}/{inpath} to {outpath}: {str(e)}")
        raise e

def download_with_range(bucket, inpath, outpath, startTime, duration):
    """
    Download a specific range of video from S3 with ffmpeg streaming.
    Falls back to full download + local trim if streaming fails.
    """
    try:
        return _download_with_range_streaming(bucket, inpath, outpath, startTime, duration)
    except Exception as e:
        print(f"Streaming method failed: {e}")
        print("Attempting fallback method...")
        return _download_with_range_fallback(bucket, inpath, outpath, startTime, duration)

def _download_with_range_streaming(bucket, inpath, outpath, startTime, duration, max_retries=2):
    """Download with range using ffmpeg streaming from presigned URL"""
    s3 = boto3.client('s3')
    
    for attempt in range(max_retries + 1):
        try:
            # Generate fresh presigned URL for each attempt
            presigned_url = s3.generate_presigned_url(
                'get_object', 
                Params={'Bucket': bucket, 'Key': inpath}, 
                ExpiresIn=3600
            )
            
            # Use -ss after -i for accurate frame-accurate seeking
            # This is necessary because -ss before -i with -c copy can only seek to keyframes,
            # which can result in corrupted files that OpenCV can't read
            # Placing -ss after -i forces FFmpeg to decode and seek accurately
            cmd = [
                get_ffmpeg(),
                '-y',                                    # Overwrite output file
                '-protocol_whitelist', 'pipe,file,http,https,tcp,tls,crypto',  # Allow HTTPS protocols
                '-reconnect', '1',                       # Enable reconnection on network issues
                '-reconnect_at_eof', '1',               # Reconnect at end of file
                '-reconnect_streamed', '1',             # Reconnect for streamed content
                '-reconnect_delay_max', '5',            # Max delay between reconnects
                '-i', presigned_url,                    # Input URL
                '-ss', str(startTime),                  # Start time AFTER input (accurate seeking)
                '-t', str(duration),                    # Duration
                '-c:v', 'libx264',                      # Re-encode video (needed for accurate seeking)
                '-preset', 'ultrafast',                 # Fast encoding
                '-crf', '23',                           # Good quality
                '-c:a', 'aac',                         # Re-encode audio
                '-b:a', '128k',                         # Audio bitrate
                '-avoid_negative_ts', 'make_zero',      # Handle negative timestamps
                '-fflags', '+genpts',                   # Generate presentation timestamps
                outpath
            ]
            
            print(f"Attempt {attempt + 1}: Downloading range {startTime}s-{float(startTime) + float(duration)}s from {inpath}")
            
            # Run with timeout and better error handling
            result = subprocess.run(
                cmd, 
                check=True, 
                capture_output=True, 
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            print(f"✓ Successfully downloaded range using streaming method")
            return True
            
        except subprocess.TimeoutExpired:
            print(f"Attempt {attempt + 1} timed out")
            if attempt == max_retries:
                raise Exception("ffmpeg streaming timed out after all retries")
        except subprocess.CalledProcessError as e:
            print(f"Attempt {attempt + 1} failed with return code {e.returncode}")
            print(f"stderr: {e.stderr}")
            if attempt == max_retries:
                raise Exception(f"ffmpeg streaming failed: {e.stderr}")
        except Exception as e:
            print(f"Attempt {attempt + 1} failed with error: {e}")
            if attempt == max_retries:
                raise e
                
        # Wait before retry
        if attempt < max_retries:
            import time
            time.sleep(2 ** attempt)  # Exponential backoff

def _download_with_range_fallback(bucket, inpath, outpath, startTime, duration):
    """
    Fallback method: download full file first, then trim locally.
    More reliable but uses more bandwidth and storage.
    """
    import tempfile
    
    print(f"Using fallback method: full download + local trim")
    
    # Create temporary file for full download
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
        temp_full_path = temp_file.name
    
    try:
        # Download full file
        print(f"Downloading full file to temporary location...")
        s3 = boto3.client('s3')
        s3.download_file(bucket, inpath, temp_full_path)
        
        # Trim locally using ffmpeg
        print(f"Trimming video locally: {startTime}s-{float(startTime) + float(duration)}s")
        cmd = [
            get_ffmpeg(),
            '-y',
            '-i', temp_full_path,
            '-ss', str(startTime),
            '-t', str(duration),
            '-c', 'copy',
            '-avoid_negative_ts', 'make_zero',
            outpath
        ]
        
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=120  # 2 minute timeout for local operation
        )
        
        print(f"✓ Successfully created trimmed video using fallback method")
        return True
        
    finally:
        # Clean up temporary file
        try:
            if os.path.exists(temp_full_path):
                os.unlink(temp_full_path)
                print(f"✓ Cleaned up temporary file: {temp_full_path}")
        except Exception as e:
            print(f"⚠ Warning: Could not clean up temporary file {temp_full_path}: {e}")
    
def validate_event_data(event: dict) -> dict:
    """Validate and parse Lambda event data"""
    print(f"Parsing event data: {event}")
    
    # Required fields for green screen removal
    required_fields = ['id', 'bucket', 'tenant', 'snsTopicArn', 'inFilePath', 'outFilePath']
    missing_fields = [field for field in required_fields if field not in event]
    
    if missing_fields:
        raise ValueError(f"Missing required fields in event: {missing_fields}")   
    
    data = event if isinstance(event, dict) else json.loads(event)
    
    # Validate that either backgroundColor or backgroundImage is provided
    has_bg_color = data.get('backgroundColor')
    has_bg_image = data.get('backgroundImage')
    
    if not has_bg_color and not has_bg_image:
        print("Warning: No background specified, will use default white background")
    
    return data

def cleanup_tmp_directory():
    """Clean up entire /tmp directory"""
    try:
        for filename in os.listdir('/tmp'):
            file_path = os.path.join('/tmp', filename)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except:
                pass
        print("Cleaned up /tmp directory")
    except Exception as e:
        print(f"Failed to clean up /tmp directory: {str(e)}")
        pass

def get_file_size(file_path: str) -> int:
    """Get file size in bytes"""
    try:
        return os.path.getsize(file_path)
    except OSError:
        return 0

def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format"""
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024.0 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f} {size_names[i]}"

def generate_output_path(input_path: str, suffix: str = "greenscreen_removed") -> str:
    """Generate output file path based on input path"""
    # Split the path into directory, filename, and extension
    dir_path = os.path.dirname(input_path)
    filename = os.path.basename(input_path)
    name, ext = os.path.splitext(filename)
    
    # Generate new filename with suffix
    new_filename = f"{name}_{suffix}{ext}"
    
    # Combine with directory path
    if dir_path:
        return os.path.join(dir_path, new_filename)
    else:
        return new_filename

def get_shared_memory_path(filename: str) -> str:
    """Get a path in shared memory for a specific filename"""
    shm_dir = '/dev/shm'
    if os.path.exists(shm_dir):
        path = os.path.join(shm_dir, filename)
        print(f"Using shared memory path: {path}")
        return path
    else:
        # Fallback to /tmp
        path = os.path.join('/tmp', filename)
        print(f"Shared memory not available, using /tmp path: {path}")
        return path
