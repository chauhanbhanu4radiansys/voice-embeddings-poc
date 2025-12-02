"""
Query Pinecone for similar transcriptions using text queries.

This script provides a command-line interface for searching transcription embeddings.

Usage:
    python query_pinecone.py "search query text"
    python query_pinecone.py "search query text" --top-k 5 --namespace default

Requirements:
    - OPENAI_API_KEY environment variable
    - PINECONE_API_KEY environment variable
"""

import os
import sys
import argparse
from helper import query_similar_transcriptions
from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Query Pinecone for similar transcriptions using text search"
    )
    parser.add_argument(
        "query",
        type=str,
        help="Text query to search for"
    )
    parser.add_argument(
        "--index-name",
        type=str,
        default="vfxai-large",
        help="Pinecone index name (default: vfxai-large)"
    )
    parser.add_argument(
        "--namespace",
        type=str,
        default="default",
        help="Pinecone namespace (default: default)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of results to return (default: 10)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="text-embedding-3-large",
        help="OpenAI embedding model (default: text-embedding-3-large)"
    )
    parser.add_argument(
        "--user-id",
        type=str,
        help="Filter by user ID"
    )
    parser.add_argument(
        "--account-id",
        type=str,
        help="Filter by account ID"
    )
    parser.add_argument(
        "--video-id",
        type=str,
        help="Filter by video ID"
    )
    
    args = parser.parse_args()
    
    # Get API keys
    openai_api_key = os.environ.get('OPENAI_API_KEY')
    pinecone_api_key = os.environ.get('PINECONE_API_KEY')
    
    if not openai_api_key:
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        sys.exit(1)
    
    if not pinecone_api_key:
        print("❌ Error: PINECONE_API_KEY environment variable not set")
        sys.exit(1)
    
    # Build filter
    filter_dict = {}
    if args.user_id:
        filter_dict["userId"] = args.user_id
    if args.account_id:
        filter_dict["accountId"] = args.account_id
    if args.video_id:
        filter_dict["videoId"] = args.video_id
    
    print("\n" + "=" * 80)
    print("Transcription Semantic Search")
    print("=" * 80)
    print(f"Query: {args.query}")
    print(f"Index: {args.index_name}")
    print(f"Namespace: {args.namespace}")
    print(f"Top K: {args.top_k}")
    print(f"Model: {args.model}")
    if filter_dict:
        print(f"Filters: {filter_dict}")
    print("-" * 80)
    
    try:
        # Query Pinecone
        results = query_similar_transcriptions(
            pinecone_api_key=pinecone_api_key,
            index_name=args.index_name,
            query_text=args.query,
            openai_api_key=openai_api_key,
            top_k=args.top_k,
            namespace=args.namespace,
            filter_dict=filter_dict if filter_dict else None,
            model=args.model
        )
        
        if not results:
            print("\n📭 No results found.")
            return
        
        print(f"\n✅ Found {len(results)} similar transcription chunks:\n")
        
        for i, match in enumerate(results, 1):
            print(f"{'=' * 80}")
            print(f"Result {i}")
            print(f"{'=' * 80}")
            print(f"Score: {match['score']:.4f}")
            print(f"ID: {match['id']}")
            
            metadata = match['metadata']
            print(f"\nMetadata:")
            print(f"  Transcription ID: {metadata.get('transcription_id', 'N/A')}")
            print(f"  Chunk Index: {metadata.get('chunk_index', 'N/A')}")
            print(f"  Position: {metadata.get('start_pos', 'N/A')}-{metadata.get('end_pos', 'N/A')}")
            print(f"  Characters: {metadata.get('char_count', 'N/A')}")
            print(f"  Model: {metadata.get('model', 'N/A')}")
            
            if 'userId' in metadata:
                print(f"  User ID: {metadata['userId']}")
            if 'accountId' in metadata:
                print(f"  Account ID: {metadata['accountId']}")
            if 'videoId' in metadata:
                print(f"  Video ID: {metadata['videoId']}")
            
            text_preview = metadata.get('text_preview', 'N/A')
            print(f"\nText Preview:")
            print(f"  {text_preview}")
            print()
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

