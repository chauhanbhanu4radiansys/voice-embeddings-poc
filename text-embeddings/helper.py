import boto3
import json
import os
import shutil
from typing import Optional, Dict, Any, List
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec


def get_s3_object_content(bucket: str, key: str) -> str:
    """
    Download and read content from S3 object.
    If the file is a JSON transcription, extracts just the text content.
    
    Args:
        bucket: S3 bucket name
        key: S3 object key
    
    Returns:
        Content of the S3 object as string (extracted text if JSON)
    """
    try:
        s3_client = boto3.client('s3')
        response = s3_client.get_object(Bucket=bucket, Key=key)
        content = response['Body'].read().decode('utf-8')
        
        # If it's a JSON file, try to extract the transcription text
        if key.endswith('.json'):
            try:
                data = json.loads(content)
                
                # Check for common transcription JSON structures
                if 'transcription_data' in data and 'text' in data['transcription_data']:
                    # Format: { "transcription_data": { "text": "..." } }
                    extracted_text = data['transcription_data']['text']
                    print(f"Extracted {len(extracted_text)} chars from transcription_data.text")
                    return extracted_text
                elif 'text' in data:
                    # Format: { "text": "..." }
                    extracted_text = data['text']
                    print(f"Extracted {len(extracted_text)} chars from text field")
                    return extracted_text
                else:
                    print("JSON file but no recognized text field, using raw content")
                    return content
            except json.JSONDecodeError:
                print("Failed to parse as JSON, using raw content")
                return content
        
        return content
    except Exception as e:
        print(f"Failed to read S3 object {bucket}/{key}: {str(e)}")
        raise e


def chunk_text(text: str, chunk_size: int = 8000, overlap: int = 200) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks for embedding.
    OpenAI's text-embedding-3-large supports up to 8191 tokens (~32,000 chars).
    
    Args:
        text: Input text to chunk
        chunk_size: Maximum characters per chunk (default: 8000)
        overlap: Overlap between chunks in characters (default: 200)
    
    Returns:
        List of chunk dictionaries with text, start_pos, end_pos
    """
    if not text or len(text) == 0:
        return []
    
    chunks = []
    start = 0
    chunk_index = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # If not the last chunk, try to break at sentence boundary
        if end < len(text):
            # Look for sentence endings within the last 500 characters
            last_period = text.rfind('.', end - 500, end)
            last_question = text.rfind('?', end - 500, end)
            last_exclamation = text.rfind('!', end - 500, end)
            
            boundary = max(last_period, last_question, last_exclamation)
            if boundary > start:
                end = boundary + 1
        
        chunk_text = text[start:end].strip()
        
        if chunk_text:
            chunks.append({
                'text': chunk_text,
                'start_pos': start,
                'end_pos': end,
                'chunk_index': chunk_index,
                'char_count': len(chunk_text)
            })
            chunk_index += 1
        
        # Move start position with overlap
        start = end - overlap if end < len(text) else len(text)
    
    print(f"Split text into {len(chunks)} chunks")
    return chunks


def generate_text_embeddings(
    api_key: str,
    text: str,
    model: str = "text-embedding-3-large",
    chunk_size: int = 8000,
    overlap: int = 200
) -> Dict[str, Any]:
    """
    Generate text embeddings using OpenAI API.
    
    Args:
        api_key: OpenAI API key
        text: Input text to embed
        model: OpenAI embedding model (default: text-embedding-3-large)
                Options: text-embedding-3-large (1536 dim), text-embedding-3-large (3072 dim)
        chunk_size: Maximum characters per chunk
        overlap: Overlap between chunks
    
    Returns:
        Dictionary containing embeddings and metadata
    """
    try:
        # Initialize OpenAI client
        client = OpenAI(api_key=api_key)
        
        # Chunk the text
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        
        if not chunks:
            raise ValueError("No text content to embed")
        
        print(f"Generating embeddings for {len(chunks)} chunks using {model}")
        
        # Generate embeddings for each chunk
        embeddings_data = []
        total_tokens = 0
        
        for chunk in chunks:
            print(f"Processing chunk {chunk['chunk_index']} ({chunk['char_count']} chars)")
            
            # Call OpenAI API
            response = client.embeddings.create(
                input=chunk['text'],
                model=model
            )
            
            embedding_vector = response.data[0].embedding
            tokens_used = response.usage.total_tokens
            total_tokens += tokens_used
            
            embeddings_data.append({
                'chunk_index': chunk['chunk_index'],
                'start_pos': chunk['start_pos'],
                'end_pos': chunk['end_pos'],
                'char_count': chunk['char_count'],
                'text_preview': chunk['text'][:200] + '...' if len(chunk['text']) > 200 else chunk['text'],
                'embedding': embedding_vector,
                'embedding_dimension': len(embedding_vector),
                'tokens_used': tokens_used
            })
            
            print(f"Chunk {chunk['chunk_index']}: dimension={len(embedding_vector)}, tokens={tokens_used}")
        
        result = {
            'model': model,
            'total_chunks': len(embeddings_data),
            'total_tokens': total_tokens,
            'total_chars': len(text),
            'embeddings': embeddings_data
        }
        
        print(f"Successfully generated {len(embeddings_data)} embeddings")
        print(f"Total tokens used: {total_tokens}")
        
        return result
        
    except Exception as e:
        print(f"Error generating text embeddings: {str(e)}")
        raise e


def store_embeddings_in_pinecone(
    pinecone_api_key: str,
    index_name: str,
    transcription_id: str,
    transcription_path: str,
    embeddings_data: Dict[str, Any],
    namespace: Optional[str] = None,
    user_id: Optional[str] = None,
    account_id: Optional[str] = None,
    video_ref_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Store transcription embeddings in Pinecone vector database.
    
    Args:
        pinecone_api_key: Pinecone API key
        index_name: Name of the Pinecone index
        transcription_id: Unique identifier for the transcription
        transcription_path: S3 path of the transcription
        embeddings_data: Dictionary containing embeddings from OpenAI
        namespace: Optional namespace for organizing vectors
        user_id: User ID for search filtering
        account_id: Account ID for search filtering
        video_id: Associated video ID for cross-referencing
    
    Returns:
        Dictionary with storage results
    """
    try:
        # Initialize Pinecone
        pc = Pinecone(api_key=pinecone_api_key)
        
        # Get embedding dimension from first embedding
        embedding_dim = embeddings_data['embeddings'][0]['embedding_dimension']
        
        # Check if index exists, create if it doesn't
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        
        if index_name not in existing_indexes:
            print(f"Creating Pinecone index: {index_name}")
            
            try:
                pc.create_index(
                    name=index_name,
                    dimension=embedding_dim,
                    metric="cosine",  # Cosine similarity for text embeddings
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )
                print(f"Index {index_name} created successfully (serverless)")
            except Exception as e:
                if "serverless" in str(e).lower() or "forbidden" in str(e).lower():
                    print(f"Serverless not available, please create index manually in Pinecone dashboard")
                    print(f"Index configuration: name={index_name}, dimension={embedding_dim}, metric=cosine")
                raise
        
        # Connect to the index
        index = pc.Index(index_name)
        
        vectors_to_upsert = []
        model = embeddings_data['model']
        
        # Prepare vectors for each chunk
        for emb in embeddings_data['embeddings']:
            vector_id = f"{transcription_id}_chunk_{emb['chunk_index']}"
            
            metadata = {
                "transcription_id": transcription_id,
                "transcription_path": transcription_path,
                "type": "transcription",
                "chunk_index": emb['chunk_index'],
                "start_pos": emb['start_pos'],
                "end_pos": emb['end_pos'],
                "char_count": emb['char_count'],
                "text_preview": emb['text_preview'],
                "model": model,
                "tokens_used": emb['tokens_used']
            }
            
            # Add optional metadata
            if user_id:
                metadata["userId"] = user_id
            if account_id:
                metadata["accountId"] = account_id
            if video_ref_id:
                metadata["videoRefId"] = video_ref_id
            
            vectors_to_upsert.append({
                "id": vector_id,
                "values": emb['embedding'],
                "metadata": metadata
            })
            
            print(f"Prepared embedding: {vector_id}")
        
        print(f"Prepared {len(vectors_to_upsert)} vectors for Pinecone")
        
        # Upsert vectors in batches of 100
        batch_size = 100
        total_upserted = 0
        
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            if namespace:
                index.upsert(vectors=batch, namespace=namespace)
            else:
                index.upsert(vectors=batch)
            total_upserted += len(batch)
            print(f"Upserted batch: {total_upserted}/{len(vectors_to_upsert)} vectors")
        
        # Get index stats
        stats = index.describe_index_stats()
        
        result = {
            "success": True,
            "index_name": index_name,
            "namespace": namespace or "default",
            "vectors_upserted": total_upserted,
            "total_chunks": len(embeddings_data['embeddings']),
            "embedding_dimension": embedding_dim,
            "index_total_vectors": stats.total_vector_count,
            "transcription_id": transcription_id
        }
        
        print(f"Successfully stored {total_upserted} vectors in Pinecone")
        print(f"Index now contains {stats.total_vector_count} total vectors")
        
        return result
        
    except Exception as e:
        print(f"Error storing embeddings in Pinecone: {str(e)}")
        raise e


def query_similar_transcriptions(
    pinecone_api_key: str,
    index_name: str,
    query_text: str,
    openai_api_key: str,
    top_k: int = 10,
    namespace: Optional[str] = None,
    filter_dict: Optional[Dict[str, Any]] = None,
    model: str = "text-embedding-3-large"
) -> List[Dict[str, Any]]:
    """
    Query Pinecone for similar transcriptions based on text query.
    
    Args:
        pinecone_api_key: Pinecone API key
        index_name: Name of the Pinecone index
        query_text: Text query to search for
        openai_api_key: OpenAI API key for embedding the query
        top_k: Number of similar results to return
        namespace: Optional namespace to query
        filter_dict: Optional metadata filters
        model: OpenAI embedding model to use
    
    Returns:
        List of similar vectors with scores and metadata
    """
    try:
        # Generate embedding for query text
        client = OpenAI(api_key=openai_api_key)
        response = client.embeddings.create(
            input=query_text,
            model=model
        )
        query_vector = response.data[0].embedding
        
        # Query Pinecone
        pc = Pinecone(api_key=pinecone_api_key)
        index = pc.Index(index_name)
        
        query_params = {
            "vector": query_vector,
            "top_k": top_k,
            "include_metadata": True
        }
        
        if namespace:
            query_params["namespace"] = namespace
        if filter_dict:
            query_params["filter"] = filter_dict
        
        results = index.query(**query_params)
        
        matches = []
        for match in results.matches:
            matches.append({
                "id": match.id,
                "score": match.score,
                "metadata": match.metadata
            })
        
        print(f"Found {len(matches)} similar transcription chunks")
        return matches
        
    except Exception as e:
        print(f"Error querying Pinecone: {str(e)}")
        raise e


def notify(tenant: str, id: str, success: bool, sns_topic_arn: str, type: str, data: dict = {}):
    """Send SNS notification with task results."""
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
        raise e


def validate_event_data(event: dict) -> dict:
    """Validate required event fields."""
    print(f"Parsing event data: {event}")
    required_fields = ['id', 'bucket', 'tenant', 'snsTopicArn', 'inFilePath']

    missing_fields = [field for field in required_fields if field not in event]
    if missing_fields:
        raise ValueError(f"Missing required fields in event: {missing_fields}")
    
    data = event if isinstance(event, dict) else json.loads(event)
    
    return data


def cleanup_tmp_directory():
    """Clean up entire /tmp directory."""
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