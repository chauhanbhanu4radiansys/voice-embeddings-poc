#!/usr/bin/env python3
"""
Test script for Voice Identification Docker container.
Run from voice-identification directory: python test_docker.py

This script tests both flows:
- Flow 1: Create embeddings from audio/video file
- Flow 2: Query similar speakers from audio/video file
"""

import os
import json
import subprocess
import sys
from pathlib import Path

# ============================================================================
# CONFIGURATION - Update these paths to your test files
# ============================================================================

# Current directory is voice-identification (where this script lives)
VOICE_ID_DIR = Path(__file__).parent.absolute()
LAMBDA_DIR = VOICE_ID_DIR / "lambda"
REPO_ROOT = VOICE_ID_DIR.parent
DOWNLOADS_DIR = Path.home() / "Downloads"
OUTPUT_DIR = Path("/tmp/voice-identification-test")

IMAGE_NAME = "voice-identification"
IMAGE_TAG = "latest"
DATA_DIR = "/data"  # Inside container

# Test files - UPDATE THESE PATHS TO YOUR FILES
TEST_AUDIO_FILE = DOWNLOADS_DIR / "round_table.mp4"  # For Flow 1: Create embeddings
TEST_QUERY_FILE = DOWNLOADS_DIR / "billie.mp4"       # For Flow 2: Query speakers

# ============================================================================

GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[1;33m'
BLUE = '\033[0;34m'
NC = '\033[0m'


def print_header(text):
    """Print formatted header."""
    print(f"\n{GREEN}{'='*70}{NC}")
    print(f"{GREEN}{text:^70}{NC}")
    print(f"{GREEN}{'='*70}{NC}\n")


def print_step(step_num, total, text):
    """Print step information."""
    print(f"{BLUE}[{step_num}/{total}]{NC} {text}")


def check_docker():
    """Check if Docker is running."""
    try:
        subprocess.run(["docker", "info"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(f"{RED}Error: Docker is not running or not installed{NC}")
        print("Please start Docker Desktop and try again.")
        return False


def get_pinecone_key():
    """Get Pinecone API key from environment or .env file."""
    # Check environment variable first
    key = os.environ.get("PINECONE_API_KEY")
    if key:
        return key
    
    # Check .env file in repo root
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                if line.startswith("PINECONE_API_KEY"):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    return key
    
    return None


def build_image():
    """Build Docker image."""
    print_step(1, 3, "Building Docker image...")
    print(f"   Image: {IMAGE_NAME}:{IMAGE_TAG}")
    print(f"   Dockerfile: {LAMBDA_DIR / 'Dockerfile'}")
    print(f"   Build context: {VOICE_ID_DIR}")
    print()
    
    # Build from voice-identification directory (build context)
    cmd = [
        "docker", "build",
        "-f", "lambda/Dockerfile",
        "-t", f"{IMAGE_NAME}:{IMAGE_TAG}",
        "."  # Build context is current directory (voice-identification)
    ]
    
    result = subprocess.run(cmd, cwd=VOICE_ID_DIR)
    
    if result.returncode != 0:
        print(f"\n{RED}✗ Docker build failed{NC}")
        sys.exit(1)
    
    print(f"{GREEN}✓ Image built successfully{NC}\n")


def test_flow1_create():
    """Test Flow 1: Create embeddings."""
    print_step(2, 3, "Testing Flow 1: Create Embeddings")
    print(f"   Input file: {TEST_AUDIO_FILE}")
    
    if not TEST_AUDIO_FILE.exists():
        print(f"\n{RED}✗ Error: Test file not found: {TEST_AUDIO_FILE}{NC}")
        print(f"{YELLOW}   Please update TEST_AUDIO_FILE in the script{NC}\n")
        return False
    
    # Create test event
    test_event = {
        "id": f"test-create-{os.getpid()}",
        "bucket": "test-bucket",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:123456789:test-topic",
        "flowType": "create",
        "inFilePath": f"{DATA_DIR}/{TEST_AUDIO_FILE.name}",
        "pineconeIndexName": "speakers",
        "nSpeakers": 0,  # Auto-detect
        "minSegmentDuration": 3.0,
        "maxSegmentDuration": 5.0
    }
    
    # Create Python script to run in container
    script = f"""
import json
import sys
import os
# Lambda base image uses /var/task as LAMBDA_TASK_ROOT
lambda_task_root = os.environ.get('LAMBDA_TASK_ROOT', '/var/task')
sys.path.insert(0, lambda_task_root)
import torchaudio_patch  # Must import before speechbrain
from handler import handler

event = json.loads('''{json.dumps(test_event)}''')
try:
    result = handler(event, None)
    print('\\n{GREEN}✅ Flow 1 completed successfully!{NC}')
    print(f'Result: {{result}}')
except Exception as e:
    print(f'\\n{RED}❌ Flow 1 failed: {{e}}{NC}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
"""
    
    # Run container
    # Override Lambda entrypoint to run Python directly
    cmd = [
        "docker", "run", "--rm",
        "--entrypoint", "python",
        "-e", "RUNTIME_ENVIRONMENT=local",
        "-e", f"PINECONE_API_KEY={get_pinecone_key()}",
        "-v", f"{DOWNLOADS_DIR}:{DATA_DIR}",
        f"{IMAGE_NAME}:{IMAGE_TAG}",
        "-c", script
    ]
    
    print(f"   Running container...")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print(f"{GREEN}✓ Flow 1 test passed{NC}\n")
        return True
    else:
        print(f"{RED}✗ Flow 1 test failed{NC}\n")
        return False


def test_flow2_query():
    """Test Flow 2: Query similar speakers."""
    print_step(3, 3, "Testing Flow 2: Query Similar Speakers")
    print(f"   Query file: {TEST_QUERY_FILE}")
    
    if not TEST_QUERY_FILE.exists():
        print(f"\n{RED}✗ Error: Test file not found: {TEST_QUERY_FILE}{NC}")
        print(f"{YELLOW}   Please update TEST_QUERY_FILE in the script{NC}\n")
        return False
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Create test event
    test_event = {
        "id": f"test-query-{os.getpid()}",
        "bucket": "test-bucket",
        "tenant": "vfxai",
        "snsTopicArn": "arn:aws:sns:us-east-1:123456789:test-topic",
        "flowType": "query",
        "inFilePath": f"{DATA_DIR}/{TEST_QUERY_FILE.name}",
        "outFilePath": "/tmp/output/query_results.json",
        "pineconeIndexName": "speakers",
        "topK": 10
    }
    
    # Create Python script to run in container
    script = f"""
import json
import sys
import os
# Lambda base image uses /var/task as LAMBDA_TASK_ROOT
lambda_task_root = os.environ.get('LAMBDA_TASK_ROOT', '/var/task')
sys.path.insert(0, lambda_task_root)
import torchaudio_patch  # Must import before speechbrain
from handler import handler

event = json.loads('''{json.dumps(test_event)}''')
try:
    result = handler(event, None)
    print('\\n{GREEN}✅ Flow 2 completed successfully!{NC}')
    print(f'Result: {{result}}')
except Exception as e:
    print(f'\\n{RED}❌ Flow 2 failed: {{e}}{NC}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
"""
    
    # Run container
    # Override Lambda entrypoint to run Python directly
    cmd = [
        "docker", "run", "--rm",
        "--entrypoint", "python",
        "-e", "RUNTIME_ENVIRONMENT=local",
        "-e", f"PINECONE_API_KEY={get_pinecone_key()}",
        "-v", f"{DOWNLOADS_DIR}:{DATA_DIR}",
        "-v", f"{OUTPUT_DIR}:/tmp/output",
        f"{IMAGE_NAME}:{IMAGE_TAG}",
        "-c", script
    ]
    
    print(f"   Running container...")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print(f"{GREEN}✓ Flow 2 test passed{NC}\n")
        
        # Show results
        results_file = OUTPUT_DIR / "query_results.json"
        if results_file.exists():
            print(f"{GREEN}Query Results:{NC}")
            with open(results_file) as f:
                results = json.load(f)
                print(json.dumps(results, indent=2)[:1500])  # First 1500 chars
                if len(json.dumps(results)) > 1500:
                    print("\n... (truncated, see full file)")
            print(f"\n   Full results: {results_file}\n")
        
        return True
    else:
        print(f"{RED}✗ Flow 2 test failed{NC}\n")
        return False


def main():
    """Main test runner."""
    print_header("Voice Identification Docker Test")
    
    # Check Docker
    if not check_docker():
        sys.exit(1)
    
    # Check Pinecone API key
    pinecone_key = get_pinecone_key()
    if not pinecone_key:
        print(f"{RED}Error: PINECONE_API_KEY not found{NC}")
        print(f"\nPlease set it one of these ways:")
        print(f"  1. Export: export PINECONE_API_KEY=your_key")
        print(f"  2. Add to .env: echo 'PINECONE_API_KEY=your_key' >> {REPO_ROOT / '.env'}")
        sys.exit(1)
    
    print(f"{GREEN}✓ PINECONE_API_KEY found{NC}")
    print(f"{GREEN}✓ Docker is running{NC}\n")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Build image
    build_image()
    
    # Test Flow 1
    flow1_success = test_flow1_create()
    
    # Test Flow 2
    flow2_success = test_flow2_query()
    
    # Summary
    print_header("Test Summary")
    print(f"Flow 1 (Create Embeddings): {'✓ PASSED' if flow1_success else '✗ FAILED/SKIPPED'}")
    print(f"Flow 2 (Query Speakers):    {'✓ PASSED' if flow2_success else '✗ FAILED/SKIPPED'}")
    print(f"\nOutput files: {OUTPUT_DIR}")
    print()


if __name__ == "__main__":
    main()

