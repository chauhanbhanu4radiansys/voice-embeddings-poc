**User**

@cussword-remover @greenscreen-removal 



explain to me the file structure that is being used here and how does the code run using handler and how do i test the handler using local.py

---

**Cursor**


Exploring the file structure and how handlers and local.py work in these containers.



Checking for a local.py in cussword-remover and reviewing the notify module:



## File Structure

Both containers follow a similar structure:

```
container-name/
├── cpu/ (or lambda/ or gpu/)
│   ├── Dockerfile          # Container build instructions
│   ├── handler.py          # Entry point for the service
│   ├── requirements.txt    # Python dependencies
│   └── local.py            # (optional) Local testing script
├── src/                    # Shared source code
│   ├── service.py          # Core business logic
│   ├── notify.py           # SNS notification utilities
│   └── helper.py           # (optional) Helper functions
└── readme.md               # Documentation
```

## How the Handler Works

### 1. Handler entry point (`handler.py`)

The handler is the entry point that:
- Receives job parameters (from Lambda event or RunPod job)
- Validates inputs
- Calls the service layer (`src/service.py`)
- Handles errors and sends notifications

**Example from `cussword-remover/cpu/handler.py`:**
```python
def handler(job):
    # Extract parameters
    id = job.get('id')
    bucket = job.get('bucket')
    inFilePath = job.get("inFilePath")
    outFilePath = job.get("outFilePath")
    
    # Call service layer
    success = process_cusswords(bucket, inFilePath, outFilePath, mode)
    
    # Notify completion
    notify(tenant, id, success, outFilePath, sns_topic_arn)
```

**Example from `greenscreen-removal/lambda/handler.py`:**
```python
def handler(event, context):  # AWS Lambda signature
    # Parse event
    job = event if isinstance(event, dict) else json.loads(event)
    
    # Process
    success, message = process_greenscreen_removal(...)
    
    # Return Lambda response
    return {'statusCode': 200, 'body': json.dumps(...)}
```

### 2. Service layer (`src/service.py`)

Contains the core logic:
- Downloads files from S3
- Processes the video/audio
- Uploads results to S3
- Handles cleanup

## How to Test with `local.py`

`local.py` is a local testing script that:
1. Imports the handler
2. Provides test data
3. Calls the handler directly

**Example from `greenscreen-removal/lambda/local.py`:**
```python
from handler import handler

DEFAULT_EVENT = {
    'id': '__id__', 
    'tenant': 'vfxai', 
    'bucket': '__bucket__', 
    'inFilePath': '__inFilePath__',
    'outFilePath': '__outFilePath__',
    # ... other params
}
```

### Creating a `local.py` for `cussword-remover`:

Since `cussword-remover` doesn't have a `local.py`, here's how to create one:

```python
# containers/cussword-remover/cpu/local.py
import json
import sys
import os

# Add parent directory to path to access src module
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from handler import handler

# Test event data
TEST_JOB = {
    'id': 'test-job-123',
    'tenant': 'vfxai',
    'bucket': 'your-test-bucket',
    'inFilePath': 'input/video.mp4',  # S3 key or full URL
    'outFilePath': 'output/processed_video.mp4',
    'mode': 'mute',  # or 'beep'
    'snsTopicArn': 'arn:aws:sns:us-west-2:123456789:test-topic'  # Optional
}

if __name__ == "__main__":
    print("Testing cussword-remover handler...")
    print(f"Job data: {json.dumps(TEST_JOB, indent=2)}")
    
    try:
        handler(TEST_JOB)
        print("\n✓ Handler completed successfully")
    except Exception as e:
        print(f"\n✗ Handler failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
```

### Running the test:

1. Set up environment variables (create `.env` file or export):
   ```bash
   export AWS_ACCESS_KEY_ID=your_key
   export AWS_SECRET_ACCESS_KEY=your_secret
   export AWS_REGION=us-west-2
   export OPENAI_API_KEY=your_openai_key  # For cussword-remover
   ```

2. Install dependencies:
   ```bash
   cd containers/cussword-remover/cpu
   pip install -r requirements.txt
   ```

3. Run the local test:
   ```bash
   python local.py
   ```

### Differences between containers:

| Aspect | cussword-remover | greenscreen-removal |
|--------|------------------|---------------------|
| **Handler signature** | `handler(job)` | `handler(event, context)` (Lambda) |
| **Entry point** | `if __name__ == "__main__"` reads `JOB_INPUTS` env var | Standard Lambda handler |
| **local.py** | ❌ Missing (needs to be created) | ✅ Exists |
| **Testing** | Can run directly: `python handler.py` | Use `local.py` to simulate Lambda event |

### Testing tips:

1. Use real S3 paths or URLs for `inFilePath` and `outFilePath`
2. Ensure AWS credentials are configured
3. For `greenscreen-removal`, you can test with different background types:
   ```python
   TEST_JOB = {
       'backgroundType': 'color',  # or 'image' or 'video'
       'backgroundColor': '#FF0000',  # Red background
       # OR
       'backgroundImage': 's3://bucket/background.jpg',
       # OR
       'backgroundVideo': 's3://bucket/background.mp4',
   }
   ```

This structure separates concerns: handlers handle I/O and orchestration, while services contain the business logic.

```plaintext
container-name/
├── cpu/ (or lambda/ or gpu/)
│   ├── Dockerfile          # Container build instructions
│   ├── handler.py          # Entry point for the service
│   ├── requirements.txt    # Python dependencies
│   └── local.py            # (optional) Local testing script
├── src/                    # Shared source code
│   ├── service.py          # Core business logic
│   ├── notify.py           # SNS notification utilities
│   └── helper.py           # (optional) Helper functions
└── readme.md               # Documentation
```

```python
def handler(job):
    # Extract parameters
    id = job.get('id')
    bucket = job.get('bucket')
    inFilePath = job.get("inFilePath")
    outFilePath = job.get("outFilePath")
    
    # Call service layer
    success = process_cusswords(bucket, inFilePath, outFilePath, mode)
    
    # Notify completion
    notify(tenant, id, success, outFilePath, sns_topic_arn)
```

```python
def handler(event, context):  # AWS Lambda signature
    # Parse event
    job = event if isinstance(event, dict) else json.loads(event)
    
    # Process
    success, message = process_greenscreen_removal(...)
    
    # Return Lambda response
    return {'statusCode': 200, 'body': json.dumps(...)}
```

```python
from handler import handler

DEFAULT_EVENT = {
    'id': '__id__', 
    'tenant': 'vfxai', 
    'bucket': '__bucket__', 
    'inFilePath': '__inFilePath__',
    'outFilePath': '__outFilePath__',
    # ... other params
}
```

```python
# containers/cussword-remover/cpu/local.py
import json
import sys
import os

# Add parent directory to path to access src module
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from handler import handler

# Test event data
TEST_JOB = {
    'id': 'test-job-123',
    'tenant': 'vfxai',
    'bucket': 'your-test-bucket',
    'inFilePath': 'input/video.mp4',  # S3 key or full URL
    'outFilePath': 'output/processed_video.mp4',
    'mode': 'mute',  # or 'beep'
    'snsTopicArn': 'arn:aws:sns:us-west-2:123456789:test-topic'  # Optional
}

if __name__ == "__main__":
    print("Testing cussword-remover handler...")
    print(f"Job data: {json.dumps(TEST_JOB, indent=2)}")
    
    try:
        handler(TEST_JOB)
        print("\n✓ Handler completed successfully")
    except Exception as e:
        print(f"\n✗ Handler failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
```

```shellscript
   export AWS_ACCESS_KEY_ID=your_key
   export AWS_SECRET_ACCESS_KEY=your_secret
   export AWS_REGION=us-west-2
   export OPENAI_API_KEY=your_openai_key  # For cussword-remover
```

```shellscript
   cd containers/cussword-remover/cpu
   pip install -r requirements.txt
```

```shellscript
   python local.py
```

```python
   TEST_JOB = {
       'backgroundType': 'color',  # or 'image' or 'video'
       'backgroundColor': '#FF0000',  # Red background
       # OR
       'backgroundImage': 's3://bucket/background.jpg',
       # OR
       'backgroundVideo': 's3://bucket/background.mp4',
   }
```

---

**User**

if i run local.py where will the outputs be saved?

---

**Cursor**


Tracing the code to see where outputs are saved when running `local.py`.



Tracing the code flow:



## Output Location

When you run `local.py`, the output is saved to S3, not locally.

### Flow:

1. Processing happens locally in `/tmp`:
   - Input downloaded to: `/tmp/input_video_{uuid}.mp4`
   - Output processed to: `/tmp/output_video_{uuid}.mp4`

2. Final output uploaded to S3:
   - Location: `s3://{bucket}/{outFilePath}`
   - From `service.py` line 553: `upload(bucket, local_output_path, outFilePath)`

3. Local files are cleaned up:
   - All `/tmp` files are deleted after upload (lines 555-558 in `service.py`)

### Example:

If your `local.py` has:
```python
DEFAULT_EVENT = {
    'bucket': 'my-test-bucket',
    'outFilePath': 'outputs/processed_video.mp4',
    # ...
}
```

The final output will be at:
```
s3://my-test-bucket/outputs/processed_video.mp4
```

### To Keep a Local Copy for Testing:

If you want to keep a local copy, you can:

1. Modify `local.py` to save locally before cleanup:
```python
# After handler completes, download from S3
import boto3
s3 = boto3.client('s3')
local_save_path = './output_video.mp4'
s3.download_file('my-test-bucket', 'outputs/processed_video.mp4', local_save_path)
print(f"Saved local copy to: {local_save_path}")
```

2. Or temporarily comment out the cleanup in `service.py` (lines 555-558) to keep the `/tmp` file, but this is not recommended for production code.

The design uploads to S3 and cleans up local files, so check S3 for the final output.

```python
DEFAULT_EVENT = {
    'bucket': 'my-test-bucket',
    'outFilePath': 'outputs/processed_video.mp4',
    # ...
}
```

```plaintext
s3://my-test-bucket/outputs/processed_video.mp4
```

```python
# After handler completes, download from S3
import boto3
s3 = boto3.client('s3')
local_save_path = './output_video.mp4'
s3.download_file('my-test-bucket', 'outputs/processed_video.mp4', local_save_path)
print(f"Saved local copy to: {local_save_path}")
```

