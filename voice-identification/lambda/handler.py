"""
Lambda handler for Voice Identification service.
Handles both embedding creation (flowType='create') and speaker query (flowType='query').
"""
import os
import json
import sys
import time

# Apply torchaudio compatibility patch BEFORE importing speechbrain
try:
    import torchaudio_patch
except ImportError:
    pass

# Add parent directory to path to access src module
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.notify import notify
from src.service import process_voice_identification, query_speakers
from src.helper import validate_event_data, cleanup_tmp_directory, get_local_or_s3_file, save_local_or_s3_file
from dotenv import load_dotenv

load_dotenv()


def handler(event, context):
    """
    AWS Lambda handler function for voice identification.
    
    Expected event structure:
    {
        'id': 'unique-job-id',
        'bucket': 's3-bucket-name',
        'tenant': 'tenant-id',
        'snsTopicArn': 'arn:aws:sns:region:account:topic',
        'flowType': 'create' or 'query',  # Required: 'create' for embedding generation, 'query' for similarity search
        'inFilePath': 'path/to/input/audio.mp4',  # S3 key or local path
        'outFilePath': 'path/to/output/results.json',  # Optional: for query results
        # For 'create' flow:
        'pineconeIndexName': 'speakers',  # Optional, default: 'speakers'
        'nSpeakers': 0,  # Optional, 0 = auto-detect
        'minSegmentDuration': 3.0,  # Optional, default: 3.0
        'maxSegmentDuration': 5.0,  # Optional, default: 5.0
        # For 'query' flow:
        'topK': 10,  # Optional, default: 10
    }
    """
    start_time = time.time()
    
    # Initialize variables for error handling
    id = None
    tenant = None
    sns_topic_arn = None
    
    cleanup_tmp_directory()
    
    try:
        # Validate and parse event
        event = validate_event_data(event)
        
        id = event['id']
        bucket = event['bucket']
        tenant = event['tenant']
        sns_topic_arn = event['snsTopicArn']
        in_file_path = event['inFilePath']
        flow_type = event.get('flowType', 'create')  # Default to 'create'
        
        print(f"Received job input: {json.dumps(event, indent=2)}")
        print(f"Flow type: {flow_type}")
        
        # Get Pinecone API key
        pinecone_api_key = os.environ.get('PINECONE_API_KEY')
        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY environment variable is required")
        
        # Get file path (S3 or local)
        is_local = os.environ.get('RUNTIME_ENVIRONMENT') == 'local'
        local_audio_path = get_local_or_s3_file(in_file_path, bucket if not is_local else None)
        
        if flow_type == 'create':
            # Flow 1: Create embeddings
            print("="*60)
            print("FLOW: Create Speaker Embeddings")
            print("="*60)
            
            pinecone_index_name = event.get('pineconeIndexName', 'speakers')
            n_speakers = event.get('nSpeakers', 0)
            min_segment_duration = event.get('minSegmentDuration', 3.0)
            max_segment_duration = event.get('maxSegmentDuration', 5.0)
            
            # Process audio and create embeddings
            success = process_voice_identification(
                audio_file_path=local_audio_path,
                pinecone_api_key=pinecone_api_key,
                pinecone_index_name=pinecone_index_name,
                n_speakers=n_speakers,
                min_segment_duration=min_segment_duration,
                max_segment_duration=max_segment_duration,
                audio_file_name=os.path.basename(in_file_path)
            )
            
            # Notify success/failure
            notify(
                tenant=tenant,
                id=id,
                success=success,
                sns_topic_arn=sns_topic_arn,
                type='voice-identification-create',
                data={}  # No metadata, just success/failure
            )
            
            if success:
                print(f"✓ Successfully created embeddings for job {id}")
            else:
                raise Exception("Failed to create embeddings")
            
        elif flow_type == 'query':
            # Flow 2: Query similar speakers
            print("="*60)
            print("FLOW: Query Similar Speakers")
            print("="*60)
            
            pinecone_index_name = event.get('pineconeIndexName', 'speakers')
            top_k = event.get('topK', 10)
            out_file_path = event.get('outFilePath', None)
            
            # Query Pinecone
            query_results = query_speakers(
                audio_file_path=local_audio_path,
                pinecone_api_key=pinecone_api_key,
                pinecone_index_name=pinecone_index_name,
                top_k=top_k
            )
            
            if query_results.get('success', False):
                # Save results if outFilePath provided
                if out_file_path:
                    save_local_or_s3_file(
                        data=query_results,
                        out_file_path=out_file_path,
                        bucket=bucket if not is_local else None
                    )
                
                # Notify success with query results
                notify(
                    tenant=tenant,
                    id=id,
                    success=True,
                    sns_topic_arn=sns_topic_arn,
                    type='voice-identification-query',
                    data=query_results
                )
                
                print(f"✓ Successfully queried speakers for job {id}")
                print(f"Found {len(query_results.get('matches', []))} matches")
            else:
                error_msg = query_results.get('error', 'Unknown error')
                raise Exception(f"Query failed: {error_msg}")
        
        else:
            raise ValueError(f"Invalid flowType: {flow_type}. Must be 'create' or 'query'")
        
        elapsed_time = time.time() - start_time
        print(f"\nTotal processing time: {elapsed_time:.2f}s")
        
    except Exception as e:
        error_message = str(e)
        print(f'Error processing voice identification: {error_message}')
        
        # Notify failure
        notify(
            tenant=tenant or 'unknown',
            id=id or 'unknown',
            success=False,
            sns_topic_arn=sns_topic_arn,
            type='voice-identification',
            data={'error': error_message}
        )
        
        cleanup_tmp_directory()
        raise e
    
    finally:
        cleanup_tmp_directory()

