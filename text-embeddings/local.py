"""
Local testing script for Transcription Embeddings Lambda function.

This script allows you to test the Lambda function locally without deploying it.

Usage:
    python local.py

Requirements:
    - Set OPENAI_API_KEY environment variable
    - Set PINECONE_API_KEY environment variable
    - Configure AWS credentials (for S3 access)
    - Update the test_event dictionary with your values
"""

import os
import json
from index import handler


def test_basic_embedding_from_s3():
    """Test basic transcription embedding from S3 file."""
    
    test_event = {
        "id": "test-transcription-001",
        "bucket": "vfxai-storage",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:546880358387:vfxai-sns-dev",
        "inFilePath": "dev/transcriptions/68fc8c70b50ed9a1c7206df4/transcription.json",
        "userId": "user-123",
        "accountId": "account-456",
        "videoRefId": "video-123",
        "storeToPinecone": True,
        "pineconeIndexName": "text-embeddings",
        "pineconeNamespace": "default",
    }
    
    print("=" * 80)
    print("TEST 1: Basic Embedding from S3 File")
    print("=" * 80)
    print(f"Event: {json.dumps(test_event, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
        print(f"Result: {result}")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        raise


def test_embedding_with_direct_text():
    """Test with transcription text provided directly in event."""
    
    sample_text = """
    This is a sample transcription text for testing purposes.
    The embedding system should split this into chunks and generate embeddings
    for each chunk using OpenAI's API. This text will be used to demonstrate
    the functionality of the transcription embedding lambda function.
    
    The system supports multiple features:
    - Automatic text chunking with configurable size and overlap
    - OpenAI text-embedding-3-small or text-embedding-3-large models
    - Pinecone vector storage with metadata
    - User and account filtering capabilities
    - Cross-reference with video IDs
    
    This makes it easy to perform semantic search across transcriptions
    and find relevant content based on meaning rather than exact matches.
    """
    
    test_event = {
        "id": "test-transcription-002",
        "bucket": "vfxai-storage",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:546880358387:vfxai-sns-dev",
        "inFilePath": "dev/transcriptions/68fc8c70b50ed9a1c7206df4/transcription.json",  # Not used when transcriptionText is provided
        "transcriptionText": sample_text,
        "embeddingModel": "text-embedding-3-large",
        "chunkSize": 500,  # Smaller chunks for testing
        "chunkOverlap": 50,
        "userId": "user-123",
        "accountId": "account-456",
        "storeToPinecone": True,
        "pineconeIndexName": "vfxai-large",
        "pineconeNamespace": "default",
    }
    
    print("\n" + "=" * 80)
    print("TEST 2: Embedding with Direct Text Content")
    print("=" * 80)
    print(f"Event: {json.dumps({**test_event, 'transcriptionText': sample_text[:100] + '...'}, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
        print(f"Result: {result}")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        raise


def test_large_model():
    """Test with text-embedding-3-large model (higher quality, larger dimension)."""
    
    test_event = {
        "id": "test-transcription-003",
        "bucket": "vfxai-storage",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:546880358387:vfxai-sns-dev",
        "inFilePath": "dev/transcriptions/68fc8c70b50ed9a1c7206df4/transcription.json",
        "embeddingModel": "text-embedding-3-large",  # Higher quality model
        "userId": "user-123",
        "accountId": "account-456",
        "storeToPinecone": True,
        "pineconeIndexName": "vfxai-large",  # ✅ Use the large index!
        "pineconeNamespace": "default",
    }
    
    print("\n" + "=" * 80)
    print("TEST 3: Large Embedding Model (text-embedding-3-large)")
    print("=" * 80)
    print(f"Event: {json.dumps(test_event, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
        print(f"Result: {result}")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        raise


def test_without_pinecone():
    """Test embedding generation without Pinecone storage."""
    
    sample_text = "This is a simple test transcription for embedding generation only."
    
    test_event = {
        "id": "test-transcription-004",
        "bucket": "vfxai-storage",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:546880358387:vfxai-sns-dev",
        "inFilePath": "dev/transcriptions/68fc8c70b50ed9a1c7206df4/transcription.json",
        "transcriptionText": sample_text,
        "storeToPinecone": False,  # Skip Pinecone storage
    }
    
    print("\n" + "=" * 80)
    print("TEST 4: Embedding Only (No Pinecone Storage)")
    print("=" * 80)
    print(f"Event: {json.dumps(test_event, indent=2)}")
    print("-" * 80)
    
    try:
        result = handler(test_event, None)
        print("\n✅ Test passed!")
        print(f"Result: {result}")
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        raise


def test_query_similar():
    """Test querying for similar transcriptions."""
    from helper import query_similar_transcriptions
    
    query_text = "video processing and AI features"
    
    print("\n" + "=" * 80)
    print("TEST 5: Query Similar Transcriptions")
    print("=" * 80)
    print(f"Query: {query_text}")
    print("-" * 80)
    
    try:
        openai_api_key = os.environ.get('OPENAI_API_KEY')
        pinecone_api_key = os.environ.get('PINECONE_API_KEY')
        
        if not openai_api_key or not pinecone_api_key:
            print("⚠️  Skipping: API keys not set")
            return
        
        results = query_similar_transcriptions(
            pinecone_api_key=pinecone_api_key,
            index_name="vfxai",
            query_text=query_text,
            openai_api_key=openai_api_key,
            top_k=5,
            namespace="default"
        )
        
        print("\n✅ Query successful!")
        print(f"Found {len(results)} similar transcriptions:")
        for i, match in enumerate(results, 1):
            print(f"\n{i}. Score: {match['score']:.4f}")
            print(f"   ID: {match['id']}")
            print(f"   Preview: {match['metadata'].get('text_preview', 'N/A')[:100]}...")
    except Exception as e:
        print(f"\n❌ Query failed: {str(e)}")
        raise


def check_environment():
    """Check if required environment variables are set."""
    print("=" * 80)
    print("Environment Check")
    print("=" * 80)
    
    all_good = True
    
    # Check OpenAI API key
    api_key = os.environ.get('OPENAI_API_KEY')
    if api_key:
        print(f"✅ OPENAI_API_KEY: Set (length: {len(api_key)})")
    else:
        print("❌ OPENAI_API_KEY: Not set")
        print("   Please set it with: export OPENAI_API_KEY='your-api-key'")
        all_good = False
    
    # Check Pinecone API key
    pinecone_key = os.environ.get('PINECONE_API_KEY')
    if pinecone_key:
        print(f"✅ PINECONE_API_KEY: Set (length: {len(pinecone_key)})")
    else:
        print("⚠️  PINECONE_API_KEY: Not set (Pinecone storage will be skipped)")
        print("   Set it with: export PINECONE_API_KEY='your-pinecone-api-key'")
    
    # Check AWS credentials
    try:
        import boto3
        sts = boto3.client('sts')
        identity = sts.get_caller_identity()
        print(f"✅ AWS Credentials: Configured")
        print(f"   Account: {identity['Account']}")
        print(f"   ARN: {identity['Arn']}")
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
    print("Transcription Embeddings - Local Testing")
    print("=" * 80)
    
    # Check environment
    if not check_environment():
        print("\n⚠️  Please fix environment setup before running tests.")
        return
    
    print("\n⚠️  IMPORTANT: Update the test events with your actual S3 bucket and file paths!")
    print("Edit this file (local.py) and replace placeholder values.\n")
    
    # Uncomment the tests you want to run:
    
    # Test 1: Basic embedding from S3 file
    test_basic_embedding_from_s3()
    
    # Test 2: Embedding with direct text content (recommended for initial testing)
    # test_embedding_with_direct_text()
    
    # Test 3: Using larger embedding model
    # test_large_model()
    
    # Test 4: Generate embeddings only (no Pinecone)
    # test_without_pinecone()
    
    # Test 5: Query for similar transcriptions
    # test_query_similar()
    
    print("\n" + "=" * 80)
    print("Testing Complete")
    print("=" * 80)


if __name__ == "__main__":
    main()

