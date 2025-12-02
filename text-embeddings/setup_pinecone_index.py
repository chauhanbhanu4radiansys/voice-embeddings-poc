"""
Setup Pinecone index for transcription embeddings.

This script creates a new Pinecone index with the correct dimensions and settings
for storing transcription embeddings from OpenAI.

Usage:
    python setup_pinecone_index.py --index-name my-index --dimension 1536
    python setup_pinecone_index.py --help

Requirements:
    - PINECONE_API_KEY environment variable
"""

import os
import sys
import argparse
from pinecone import Pinecone, ServerlessSpec, PodSpec
from dotenv import load_dotenv

load_dotenv()


def create_index(
    index_name: str,
    dimension: int = 1536,
    metric: str = "cosine",
    cloud: str = "aws",
    region: str = "us-east-1",
    use_serverless: bool = True
):
    """
    Create a Pinecone index for transcription embeddings.
    
    Args:
        index_name: Name of the index to create
        dimension: Embedding dimension (1536 for text-embedding-3-small, 3072 for text-embedding-3-large)
        metric: Distance metric (cosine, euclidean, or dotproduct)
        cloud: Cloud provider (aws, gcp, or azure)
        region: Cloud region
        use_serverless: Whether to use serverless (True) or pod-based (False)
    """
    api_key = os.environ.get('PINECONE_API_KEY')
    if not api_key:
        print("❌ Error: PINECONE_API_KEY environment variable not set")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("Pinecone Index Setup")
    print("=" * 80)
    print(f"Index Name: {index_name}")
    print(f"Dimension: {dimension}")
    print(f"Metric: {metric}")
    print(f"Cloud: {cloud}")
    print(f"Region: {region}")
    print(f"Type: {'Serverless' if use_serverless else 'Pod-based'}")
    print("-" * 80)
    
    try:
        # Initialize Pinecone
        pc = Pinecone(api_key=api_key)
        
        # Check if index already exists
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        
        if index_name in existing_indexes:
            print(f"\n⚠️  Index '{index_name}' already exists!")
            
            # Get index info
            index_info = pc.describe_index(index_name)
            print(f"\nExisting Index Info:")
            print(f"  Dimension: {index_info.dimension}")
            print(f"  Metric: {index_info.metric}")
            print(f"  Host: {index_info.host}")
            
            response = input("\nDo you want to delete and recreate it? (yes/no): ")
            if response.lower() != 'yes':
                print("Aborted.")
                return
            
            print(f"\nDeleting existing index '{index_name}'...")
            pc.delete_index(index_name)
            print("✅ Index deleted.")
        
        # Create the index
        print(f"\nCreating index '{index_name}'...")
        
        if use_serverless:
            try:
                pc.create_index(
                    name=index_name,
                    dimension=dimension,
                    metric=metric,
                    spec=ServerlessSpec(
                        cloud=cloud,
                        region=region
                    )
                )
                print(f"✅ Index '{index_name}' created successfully (serverless)!")
            except Exception as e:
                if "serverless" in str(e).lower() or "forbidden" in str(e).lower():
                    print("\n⚠️  Serverless not available for your account.")
                    print("Trying pod-based deployment instead...")
                    
                    pc.create_index(
                        name=index_name,
                        dimension=dimension,
                        metric=metric,
                        spec=PodSpec(
                            environment=f"{cloud}-{region}",
                            pod_type="p1.x1"
                        )
                    )
                    print(f"✅ Index '{index_name}' created successfully (pod-based)!")
                else:
                    raise
        else:
            pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=PodSpec(
                    environment=f"{cloud}-{region}",
                    pod_type="p1.x1"
                )
            )
            print(f"✅ Index '{index_name}' created successfully (pod-based)!")
        
        # Get index info
        index_info = pc.describe_index(index_name)
        print(f"\nIndex Details:")
        print(f"  Name: {index_info.name}")
        print(f"  Dimension: {index_info.dimension}")
        print(f"  Metric: {index_info.metric}")
        print(f"  Host: {index_info.host}")
        print(f"  Status: {index_info.status.state}")
        
        print("\n✅ Setup complete! You can now use this index for transcription embeddings.")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Setup Pinecone index for transcription embeddings"
    )
    parser.add_argument(
        "--index-name",
        type=str,
        default="vfxai-large",
        help="Name of the Pinecone index to create (default: vfxai-large)"
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=3072,
        help="Embedding dimension: 1536 for text-embedding-3-small, 3072 for text-embedding-3-large (default: 3072)"
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="cosine",
        choices=["cosine", "euclidean", "dotproduct"],
        help="Distance metric (default: cosine)"
    )
    parser.add_argument(
        "--cloud",
        type=str,
        default="aws",
        choices=["aws", "gcp", "azure"],
        help="Cloud provider (default: aws)"
    )
    parser.add_argument(
        "--region",
        type=str,
        default="us-east-1",
        help="Cloud region (default: us-east-1)"
    )
    parser.add_argument(
        "--pod-based",
        action="store_true",
        help="Use pod-based deployment instead of serverless"
    )
    
    args = parser.parse_args()
    
    create_index(
        index_name=args.index_name,
        dimension=args.dimension,
        metric=args.metric,
        cloud=args.cloud,
        region=args.region,
        use_serverless=not args.pod_based
    )


if __name__ == "__main__":
    main()

