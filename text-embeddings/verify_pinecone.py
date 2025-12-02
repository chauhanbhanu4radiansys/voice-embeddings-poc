"""
Verify Pinecone index setup and contents.

This script checks the Pinecone index configuration and displays statistics
about stored transcription embeddings.

Usage:
    python verify_pinecone.py
    python verify_pinecone.py --index-name my-index --namespace default

Requirements:
    - PINECONE_API_KEY environment variable
"""

import os
import sys
import argparse
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()


def verify_index(index_name: str, namespace: str = None):
    """
    Verify Pinecone index setup and display statistics.
    
    Args:
        index_name: Name of the Pinecone index
        namespace: Optional namespace to check
    """
    api_key = os.environ.get('PINECONE_API_KEY')
    if not api_key:
        print("❌ Error: PINECONE_API_KEY environment variable not set")
        sys.exit(1)
    
    print("\n" + "=" * 80)
    print("Pinecone Index Verification")
    print("=" * 80)
    
    try:
        # Initialize Pinecone
        pc = Pinecone(api_key=api_key)
        
        # List all indexes
        print("\nAvailable Indexes:")
        indexes = pc.list_indexes()
        for idx in indexes:
            print(f"  - {idx.name}")
        
        if not indexes:
            print("  No indexes found!")
            return
        
        # Check if target index exists
        index_names = [idx.name for idx in indexes]
        if index_name not in index_names:
            print(f"\n❌ Error: Index '{index_name}' not found!")
            print(f"Available indexes: {', '.join(index_names)}")
            return
        
        print(f"\n{'=' * 80}")
        print(f"Index: {index_name}")
        print(f"{'=' * 80}")
        
        # Get index details
        index_info = pc.describe_index(index_name)
        print(f"\nIndex Configuration:")
        print(f"  Name: {index_info.name}")
        print(f"  Dimension: {index_info.dimension}")
        print(f"  Metric: {index_info.metric}")
        print(f"  Host: {index_info.host}")
        print(f"  Status: {index_info.status.state}")
        
        # Connect to index
        index = pc.Index(index_name)
        
        # Get statistics
        stats = index.describe_index_stats()
        
        print(f"\nIndex Statistics:")
        print(f"  Total Vectors: {stats.total_vector_count:,}")
        
        if stats.namespaces:
            print(f"  Namespaces: {len(stats.namespaces)}")
            for ns_name, ns_stats in stats.namespaces.items():
                print(f"    - {ns_name}: {ns_stats.vector_count:,} vectors")
        else:
            print(f"  Namespaces: None (using default)")
        
        # Try to fetch a sample vector
        if namespace:
            print(f"\nChecking namespace: {namespace}")
            namespace_stats = stats.namespaces.get(namespace)
            if namespace_stats:
                print(f"  Vectors in namespace: {namespace_stats.vector_count:,}")
            else:
                print(f"  ⚠️  Namespace '{namespace}' not found or empty")
        
        # Get dimension info
        print(f"\nEmbedding Configuration:")
        if index_info.dimension == 1536:
            print(f"  Model: text-embedding-3-small (1536 dimensions)")
        elif index_info.dimension == 3072:
            print(f"  Model: text-embedding-3-large (3072 dimensions)")
        else:
            print(f"  Dimension: {index_info.dimension} (custom)")
        
        print(f"\n✅ Index '{index_name}' is properly configured and operational!")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Verify Pinecone index setup and display statistics"
    )
    parser.add_argument(
        "--index-name",
        type=str,
        default="vfxai-large",
        help="Name of the Pinecone index (default: vfxai-large)"
    )
    parser.add_argument(
        "--namespace",
        type=str,
        help="Namespace to check (optional)"
    )
    
    args = parser.parse_args()
    
    verify_index(
        index_name=args.index_name,
        namespace=args.namespace
    )


if __name__ == "__main__":
    main()

