import boto3
import json
import os

def notify(tenant, job_id, job_type, success=True, data=None, sns_topic_arn=None):
    """
    Send notification via SNS
    
    Args:
        tenant (str): Tenant ID
        job_id (str): Job ID
        job_type (str): Type of job (e.g., 'video.greenscreen-removal')
        success (bool): Whether the job was successful
        data (dict): Additional data to include in the notification
        sns_topic_arn (str): SNS topic ARN (optional, will use env var if not provided)
    """
    try:
        topic_arn = sns_topic_arn if sns_topic_arn and isinstance(sns_topic_arn, str) else os.environ.get('SNS_TOPIC_ARN')
        
        if not topic_arn:
            print("Warning: No SNS topic ARN provided, skipping notification")
            return
        
        sns = boto3.client('sns')
        
        message = {
            'id': job_id,
            'tenantId': tenant,
            'type': job_type,
            'success': success,
            'data': data or {}
        }
        
        response = sns.publish(
            TopicArn=topic_arn,
            Message=json.dumps(message),
            Subject=f"Job {job_id} - {'Success' if success else 'Failed'}"
        )
        
        print(f"SNS notification sent successfully: {response['MessageId']}")
        print(f"Message: {json.dumps(message, indent=2)}")
        
    except Exception as e:
        print(f"Error sending SNS notification: {str(e)}")
        print(f"Message that failed to send: {json.dumps(message, indent=2) if 'message' in locals() else 'N/A'}")
