# manage-weaviate.py

import os
from dotenv import load_dotenv
from weaviate import connect_to_wcs
from weaviate.classes.config import Configure
from weaviate.auth import AuthApiKey

# Load .env
load_dotenv()

WEAVIATE_URL = os.getenv("WEAVIATE_URL")             # cluster URL
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")     # API key
WEAVIATE_INDEX_NAME = os.getenv("WEAVIATE_INDEX_NAME")

missing = [
    k for k, v in {
        "WEAVIATE_URL": WEAVIATE_URL,
        "WEAVIATE_API_KEY": WEAVIATE_API_KEY,
        "WEAVIATE_INDEX_NAME": WEAVIATE_INDEX_NAME,
    }.items() if not v
]

if missing:
    raise ValueError(f"Missing env vars: {', '.join(missing)}")


# ----------------------
# Connect using v4 (correct way for WCS)
# ----------------------
client = connect_to_wcs(
    cluster_url=WEAVIATE_URL,
    auth_credentials=AuthApiKey(WEAVIATE_API_KEY)
)

# ----------------------
# Delete existing
# ----------------------
if client.collections.exists(WEAVIATE_INDEX_NAME):
    print(f"Deleting existing collection '{WEAVIATE_INDEX_NAME}'...")
    client.collections.delete(WEAVIATE_INDEX_NAME)

# ----------------------
# Create index
# ----------------------
client.collections.create(
    name=WEAVIATE_INDEX_NAME,
    vectorizer_config=Configure.Vectorizer.none(),
    vector_dimensions=192,
    vector_index_config=Configure.VectorIndex.hnsw(
        distance_metric="cosine",
        ef_construction=200,
        max_connections=64,
    ),
    properties=[
        {"name": "speaker_id", "dataType": ["string"]},
        {"name": "timestamp", "dataType": ["number"]},
        {"name": "file_name", "dataType": ["string"]},
    ]
)

print(f"Created Weaviate index '{WEAVIATE_INDEX_NAME}' (192-dim cosine).")
