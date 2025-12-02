"""
Helper functions for voice identification service.
Handles file I/O (S3 and local), validation, notifications, and cleanup.
"""
import boto3
import json
import os
import shutil
import tempfile
from typing import Optional, Dict, Any


def get_s3_object_content(bucket: str, key: str, local_path: str) -> str:
    """
    Download file from S3 to local path.
    
    Args:
        bucket: S3 bucket name
        key: S3 object key
        local_path: Local file path to save the downloaded file
    
    Returns:
        Local file path
    """
    try:
        s3_client = boto3.client('s3')
        s3_client.download_file(bucket, key, local_path)
        print(f"Downloaded S3 file {bucket}/{key} to {local_path}")
        return local_path
    except Exception as e:
        print(f"Failed to download S3 object {bucket}/{key}: {str(e)}")
        raise e


def upload_to_s3(bucket: str, local_path: str, s3_key: str, content_type: str = 'application/json') -> None:
    """
    Upload file to S3.
    
    Args:
        bucket: S3 bucket name
        local_path: Local file path to upload
        s3_key: S3 object key
        content_type: Content type for the uploaded file
    """
    try:
        s3_client = boto3.client('s3')
        s3_client.upload_file(
            local_path, 
            bucket, 
            s3_key,
            ExtraArgs={'ContentType': content_type, 'CacheControl': 'no-cache'}
        )
        print(f"Uploaded {local_path} to S3: {bucket}/{s3_key}")
    except Exception as e:
        print(f"Failed to upload to S3 {bucket}/{s3_key}: {str(e)}")
        raise e


def get_local_or_s3_file(in_file_path: str, bucket: Optional[str] = None) -> str:
    """
    Get file path - either from local filesystem or download from S3.
    
    Args:
        in_file_path: Local file path or S3 key
        bucket: S3 bucket name (if None, assumes local file)
    
    Returns:
        Local file path
    """
    is_local = os.environ.get('RUNTIME_ENVIRONMENT') == 'local'
    
    # If it's a local file path and exists, return it
    if os.path.exists(in_file_path):
        print(f"Using local file: {in_file_path}")
        return in_file_path
    
    # If bucket is provided and file doesn't exist locally, download from S3
    if bucket and not is_local:
        # Create temp file for downloaded content
        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(in_file_path)[1],
            dir='/tmp'
        )
        temp_path = temp_file.name
        temp_file.close()
        
        get_s3_object_content(bucket, in_file_path, temp_path)
        return temp_path
    
    # If local mode and file doesn't exist, raise error
    if is_local:
        raise FileNotFoundError(f"Local file not found: {in_file_path}")
    
    # Default: assume it's a local path
    return in_file_path


def save_local_or_s3_file(data: Dict[str, Any], out_file_path: str, bucket: Optional[str] = None) -> None:
    """
    Save data as JSON - either to local filesystem or upload to S3.
    
    Args:
        data: Data dictionary to save as JSON
        out_file_path: Local file path or S3 key
        bucket: S3 bucket name (if None, saves locally)
    """
    is_local = os.environ.get('RUNTIME_ENVIRONMENT') == 'local'
    
    # Create temp file with JSON data
    temp_file = tempfile.NamedTemporaryFile(
        mode='w',
        delete=False,
        suffix='.json',
        dir='/tmp'
    )
    temp_path = temp_file.name
    json.dump(data, temp_file, indent=2)
    temp_file.close()
    
    try:
        if bucket and not is_local:
            # Upload to S3
            upload_to_s3(bucket, temp_path, out_file_path, content_type='application/json')
        else:
            # Save locally
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(out_file_path) if os.path.dirname(out_file_path) else '.', exist_ok=True)
            shutil.move(temp_path, out_file_path)
            print(f"Saved local file: {out_file_path}")
    finally:
        # Clean up temp file if it still exists
        if os.path.exists(temp_path):
            os.remove(temp_path)


def notify(tenant: str, id: str, success: bool, sns_topic_arn: str, type: str, data: dict = {}):
    """
    Send SNS notification with task results.
    
    Args:
        tenant: Tenant ID
        id: Job/task ID
        success: Success status (True/False)
        sns_topic_arn: SNS topic ARN
        type: Task type (e.g., 'voice-identification')
        data: Additional data dictionary
    """
    try:
        sns = boto3.client('sns')
        message = {
            'id': id,
            'tenantId': tenant,
            'type': type,
            'success': success,
            'data': data
        }
        response = sns.publish(
            TopicArn=sns_topic_arn,
            Message=json.dumps(message)
        )
        print(f"SNS notification sent successfully for id: {id}, response: {response}")
    except Exception as e:
        print(f"Failed to send SNS notification for id: {id}, error: {str(e)}")
        # Don't raise - notification failure shouldn't fail the job
        pass


def validate_event_data(event: dict) -> dict:
    """
    Validate required event fields.
    
    Args:
        event: Event dictionary
    
    Returns:
        Validated event dictionary
    
    Raises:
        ValueError: If required fields are missing
    """
    print(f"Parsing event data: {event}")
    
    # Parse event if it's a string
    if isinstance(event, str):
        event = json.loads(event)
    
    # Required fields depend on flowType
    flow_type = event.get('flowType', 'create')  # 'create' or 'query'
    
    if flow_type == 'create':
        required_fields = ['id', 'bucket', 'tenant', 'snsTopicArn', 'inFilePath']
    else:  # query
        required_fields = ['id', 'bucket', 'tenant', 'snsTopicArn', 'inFilePath']
    
    missing_fields = [field for field in required_fields if field not in event]
    if missing_fields:
        raise ValueError(f"Missing required fields in event: {missing_fields}")
    
    return event


def cleanup_tmp_directory():
    """Clean up temporary files in /tmp directory."""
    tmp_dir = '/tmp'
    try:
        # Remove temporary files created during processing
        for filename in os.listdir(tmp_dir):
            if filename.startswith('temp_') or filename.endswith('_temp_converted.wav'):
                file_path = os.path.join(tmp_dir, filename)
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        print(f"Cleaned up temporary file: {file_path}")
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                        print(f"Cleaned up temporary directory: {file_path}")
                except Exception as e:
                    print(f"Warning: Could not clean up {file_path}: {e}")
    except Exception as e:
        print(f"Warning: Could not clean up tmp directory: {e}")

