from helper import (
    notify, 
    validate_event_data, 
    cleanup_tmp_directory, 
    get_s3_object_content,
    generate_text_embeddings,
    store_embeddings_in_pinecone
)
import os
from dotenv import load_dotenv
load_dotenv()


def handler(event, context):
    """
    Lambda handler for generating OpenAI text embeddings from transcriptions and storing in Pinecone.
    
    Expected event structure:
    {
        'id': 'unique-transcription-id',
        'bucket': 's3-bucket-name',
        'tenant': 'tenant-id',
        'snsTopicArn': 'arn:aws:sns:region:account:topic',
        'inFilePath': 'path/to/transcription.txt',
        'transcriptionText': 'Optional: direct text content instead of S3 file',
        'embeddingModel': 'text-embedding-3-large',  # Optional: OpenAI model
        'chunkSize': 8000,  # Optional: characters per chunk
        'chunkOverlap': 200,  # Optional: overlap between chunks
        'pineconeIndexName': 'transcription-embeddings',  # Optional
        'pineconeNamespace': 'default',  # Optional
        'storeToPinecone': True,  # Optional: whether to store in Pinecone
        'userId': 'user-123',  # Optional: for filtering
        'accountId': 'account-456',  # Optional: for filtering
        'videoRefId': 'video-123',  # Optional: to link with video
    }
    """
    cleanup_tmp_directory()
    data = validate_event_data(event)
    
    id = data['id']
    bucket = data['bucket']
    tenant = data['tenant']
    sns_topic_arn = data['snsTopicArn']
    inFilePath = data['inFilePath']
    
    # Optional parameters with defaults
    transcription_text = data.get('transcriptionText', None)
    embedding_model = data.get('embeddingModel', 'text-embedding-3-large')
    chunk_size = data.get('chunkSize', 8000)
    chunk_overlap = data.get('chunkOverlap', 200)
    pinecone_index_name = data.get('pineconeIndexName', 'vfxai-large')
    pinecone_namespace = data.get('pineconeNamespace', 'default')
    store_to_pinecone = data.get('storeToPinecone', True)
    user_id = data.get('userId', None)
    account_id = data.get('accountId', None)
    video_ref_id = data.get('videoRefId', None)
    
    # Get API keys from environment
    openai_api_key = os.environ.get('OPENAI_API_KEY')
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY environment variable is required")
    
    pinecone_api_key = os.environ.get('PINECONE_API_KEY')
    if store_to_pinecone and not pinecone_api_key:
        print("Warning: PINECONE_API_KEY not set, skipping Pinecone storage")
        store_to_pinecone = False

    try:
        # Get transcription text (either from event or S3)
        if transcription_text:
            print(f"Using transcription text from event ({len(transcription_text)} characters)")
            text = transcription_text
        else:
            print(f"Reading transcription from S3: {bucket}/{inFilePath}")
            text = get_s3_object_content(bucket, inFilePath)
            print(f"Read {len(text)} characters from S3")
        
        if not text or len(text.strip()) == 0:
            raise ValueError("Transcription text is empty")
        
        # Generate embeddings using OpenAI
        print(f"Generating embeddings with model: {embedding_model}")
        print(f"Chunk size: {chunk_size}, overlap: {chunk_overlap}")
        result = generate_text_embeddings(
            api_key=openai_api_key,
            text=text,
            model=embedding_model,
            chunk_size=chunk_size,
            overlap=chunk_overlap
        )
        
        print(f"Successfully generated embeddings")
        print(f"Total chunks: {result['total_chunks']}")
        print(f"Total tokens: {result['total_tokens']}")
        print(f"Model: {result['model']}")
        
        # Store embeddings in Pinecone
        pinecone_result = None
        if store_to_pinecone:
            print("Storing embeddings in Pinecone...")
            try:
                pinecone_result = store_embeddings_in_pinecone(
                    pinecone_api_key=pinecone_api_key,
                    index_name=pinecone_index_name,
                    transcription_id=id,
                    transcription_path=f"{bucket}/{inFilePath}",
                    embeddings_data=result,
                    namespace=pinecone_namespace,
                    user_id=user_id,
                    account_id=account_id,
                    video_ref_id=video_ref_id
                )
                print(f"Successfully stored {pinecone_result['vectors_upserted']} vectors in Pinecone")
                
                # Add pinecone result to response (without full embeddings to avoid size limits)
                result['pinecone'] = pinecone_result
                
                # Remove full embeddings from response to reduce SNS message size
                result['embeddings'] = [{
                    'chunk_index': emb['chunk_index'],
                    'start_pos': emb['start_pos'],
                    'end_pos': emb['end_pos'],
                    'char_count': emb['char_count'],
                    'text_preview': emb['text_preview'],
                    'embedding_dimension': emb['embedding_dimension'],
                    'tokens_used': emb['tokens_used']
                } for emb in result['embeddings']]
                
            except Exception as pinecone_error:
                print(f"Warning: Failed to store in Pinecone: {str(pinecone_error)}")
                result['pinecone'] = {
                    "success": False,
                    "error": str(pinecone_error)
                }
        
        # Notify success with embedding data
        notify(
            tenant=tenant,
            id=id,
            success=True,
            sns_topic_arn=sns_topic_arn,
            type='transcription-embeddings',
            data=result
        )
       
    except Exception as e:
        error_message = str(e)
        print(f'Error generating transcription embeddings: {error_message}')
        
        # Notify failure
        notify(
            tenant=tenant,
            id=id,
            success=False,
            sns_topic_arn=sns_topic_arn,
            type='transcription-embeddings',
            data={'error': error_message}
        )
        
        cleanup_tmp_directory()
        raise e
    finally:
        cleanup_tmp_directory() 
