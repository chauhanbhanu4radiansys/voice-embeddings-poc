"""
Local testing script for Voice Identification Lambda function.

This script allows you to test the Lambda function locally without deploying it.
Supports both local file paths and S3 paths.

Usage:
    # Set environment variable for local mode
    export RUNTIME_ENVIRONMENT=local
    
    # Run tests
    python local.py

Requirements:
    - Set PINECONE_API_KEY environment variable
    - Set AWS credentials (for S3 access if not using local mode)
    - Update test events with your file paths
"""

import os
import json
import sys

# Apply torchaudio compatibility patch BEFORE importing handler
try:
    import torchaudio_patch
except ImportError:
    pass

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from handler import handler


def test_create_embeddings_local():
    """Test creating embeddings with local file."""
    
    test_event = {
        "id": "test-voice-id-001",
        "bucket": "test-bucket",  # Not used in local mode
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:123456789:test-topic",  # Optional for local testing
        "flowType": "create",
        "inFilePath": "/Users/bhanuchauhan/Downloads/round_table.mp4",  # Local file path
        "pineconeIndexName": "speakers",
        "nSpeakers": 0,  # Auto-detect
        "minSegmentDuration": 3.0,
        "maxSegmentDuration": 5.0
    }
    
    print("=" * 80)
    print("TEST 1: Create Embeddings (Local File)")
    print("=" * 80)
    print(f"Event: {json.dumps(test_event, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


def test_create_embeddings_s3():
    """Test creating embeddings with S3 file."""
    
    test_event = {
        "id": "test-voice-id-002",
        "bucket": "your-s3-bucket",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:123456789:test-topic",
        "flowType": "create",
        "inFilePath": "audio/round_table.mp4",  # S3 key
        "pineconeIndexName": "speakers",
        "nSpeakers": 3,
        "minSegmentDuration": 3.0,
        "maxSegmentDuration": 5.0
    }
    
    print("\n" + "=" * 80)
    print("TEST 2: Create Embeddings (S3 File)")
    print("=" * 80)
    print(f"Event: {json.dumps(test_event, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


def test_query_speakers_local():
    """Test querying similar speakers with local file."""
    
    test_event = {
        "id": "test-voice-query-001",
        "bucket": "test-bucket",  # Not used in local mode
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:123456789:test-topic",
        "flowType": "query",
        "inFilePath": "/Users/bhanuchauhan/Downloads/billie.mp4",  # Local file path
        "outFilePath": "/tmp/query_results.json",  # Local output path
        "pineconeIndexName": "speakers",
        "topK": 10
    }
    
    print("\n" + "=" * 80)
    print("TEST 3: Query Similar Speakers (Local File)")
    print("=" * 80)
    print(f"Event: {json.dumps(test_event, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
        print(f"Results saved to: {test_event['outFilePath']}")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


def test_query_speakers_s3():
    """Test querying similar speakers with S3 file."""
    
    test_event = {
        "id": "test-voice-query-002",
        "bucket": "your-s3-bucket",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:123456789:test-topic",
        "flowType": "query",
        "inFilePath": "audio/snippet.mp4",  # S3 key
        "outFilePath": "results/query_results.json",  # S3 key for output
        "pineconeIndexName": "speakers",
        "topK": 5
    }
    
    print("\n" + "=" * 80)
    print("TEST 4: Query Similar Speakers (S3 File)")
    print("=" * 80)
    print(f"Event: {json.dumps(test_event, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


def check_environment():
    """Check if required environment variables are set."""
    print("=" * 80)
    print("Environment Check")
    print("=" * 80)
    
    all_good = True
    
    # Check Pinecone API key
    pinecone_key = os.environ.get('PINECONE_API_KEY')
    if pinecone_key:
        print(f"✅ PINECONE_API_KEY: Set (length: {len(pinecone_key)})")
    else:
        print("❌ PINECONE_API_KEY: Not set")
        print("   Please set it with: export PINECONE_API_KEY='your-api-key'")
        all_good = False
    
    # Check runtime environment
    runtime_env = os.environ.get('RUNTIME_ENVIRONMENT')
    if runtime_env == 'local':
        print("✅ RUNTIME_ENVIRONMENT: local (using local files)")
    else:
        print("⚠️  RUNTIME_ENVIRONMENT: Not set to 'local' (will use S3)")
        print("   Set it with: export RUNTIME_ENVIRONMENT=local")
    
    # Check AWS credentials (only needed for S3)
    if runtime_env != 'local':
        try:
            import boto3
            sts = boto3.client('sts')
            identity = sts.get_caller_identity()
            print(f"✅ AWS Credentials: Configured")
            print(f"   Account: {identity['Account']}")
        except Exception as e:
            print(f"❌ AWS Credentials: Not configured properly")
            print(f"   Error: {str(e)}")
            all_good = False
    
    print("-" * 80)
    return all_good


def main():
    """Main test runner."""
    print("\n")
    print("=" * 80)
    print("Voice Identification - Local Testing")
    print("=" * 80)
    
    # Check environment
    if not check_environment():
        print("\n⚠️  Please fix environment setup before running tests.")
        return
    
    print("\n⚠️  IMPORTANT: Update the test events with your actual file paths!")
    print("Edit this file (local.py) and replace placeholder values.\n")
    
    # Set local mode
    os.environ['RUNTIME_ENVIRONMENT'] = 'local'
    
    # Uncomment the tests you want to run:
    
    # Test 1: Create embeddings with local file
    test_create_embeddings_local()
    
    # Test 2: Create embeddings with S3 file (requires AWS credentials)
    # test_create_embeddings_s3()
    
    # Test 3: Query similar speakers with local file
    # test_query_speakers_local()
    
    # Test 4: Query similar speakers with S3 file (requires AWS credentials)
    # test_query_speakers_s3()
    
    print("\n" + "=" * 80)
    print("Testing Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()

