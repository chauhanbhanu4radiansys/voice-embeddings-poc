"""
Notification utilities for voice identification service.
"""
import boto3
import json
from typing import Dict, Any


def notify(tenant: str, id: str, success: bool, sns_topic_arn: str, type: str, data: dict = {}):
    """
    Send SNS notification with task results.
    
    Args:
        tenant: Tenant ID
        id: Job/task ID
        success: Success status (True/False)
        sns_topic_arn: SNS topic ARN
        type: Task type (e.g., 'voice-identification-create')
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

