import os
import requests
import hashlib
import hmac
import time
import json
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

def generate_hmac_signature(resource, expires, private_key):
    """Generate HMAC signature for Storyblocks API authentication"""
    hmac_key = private_key.encode('utf-8') + str(expires).encode('utf-8')
    message = resource.encode('utf-8')
    return hmac.new(hmac_key, message, hashlib.sha256).hexdigest()

def search_image_storyblocks(query):
    """Search for images using Storyblocks API"""
    print(f"Searching Storyblocks for image with query: {query}")
    
    # Get API credentials
    STORYBLOCKS_PUBLIC_KEY = os.environ.get('STORYBLOCKS_PUBLIC_KEY')
    STORYBLOCKS_PRIVATE_KEY = os.environ.get('STORYBLOCKS_PRIVATE_KEY')
    
    if not STORYBLOCKS_PUBLIC_KEY or not STORYBLOCKS_PRIVATE_KEY:
        raise Exception("STORYBLOCKS_PUBLIC_KEY and STORYBLOCKS_PRIVATE_KEY not found")
    
    if not query or not query.strip():
        print("❌ No meaningful search query provided")
        return None
    
    # Clean up the query
    words = query.strip().split()
    unique_words = []
    seen_words = set()
    
    for word in words:
        word_clean = word.strip('.,!?;:')
        if word_clean and len(word_clean) > 1 and word_clean.lower() not in seen_words:
            unique_words.append(word_clean)
            seen_words.add(word_clean.lower())
    
    final_query = ' '.join(unique_words[:12])
    
    print(f"  🖼️  Enhanced Storyblocks image search query: '{final_query}' (from query: '{query}')")
    
    # Set up authentication
    resource = '/api/v2/images/search'
    expires = int(time.time()) + 300
    hmac_signature = generate_hmac_signature(resource, expires, STORYBLOCKS_PRIVATE_KEY)
    
    params = {
        'APIKEY': STORYBLOCKS_PUBLIC_KEY,
        'EXPIRES': expires,
        'HMAC': hmac_signature,
        'keywords': final_query,
        'page': 1,
        'num_results': 20,
        'resolution': 'hd',  # Prefer HD resolution
        'user_id': 'test_user',
        'project_id': 'test_project'
    }
    
    try:
        response = requests.get(
            'https://api.storyblocks.com/api/v2/images/search',
            params=params,
            timeout=30
        )
        
        if response.status_code != 200:
            print(f"Storyblocks API error: {response.status_code} - {response.text}")
            raise Exception(f"Storyblocks API error: {response.status_code} - {response.text}")
            
        data = response.json()
        images = data.get('results', [])
        
        if not images:
            print(f"No images found for query: {final_query}")
            print(f"API Response: {json.dumps(data, indent=2)[:500]}")  # Debug: show first 500 chars
            return None
        
        # Select best image (first result for now)
        best_image = images[0]
        
        # Extract stock_item_id to get download URL (no watermark)
        stock_item_id = best_image.get('id') or best_image.get('stock_item_id') or best_image.get('stockItemId')
        
        if not stock_item_id:
            print(f"⚠ No stock_item_id found in image result")
            print(f"Image object keys: {list(best_image.keys())}")
            # Fallback to preview URL if stock_item_id not available
            image_url = best_image.get('preview_url') or best_image.get('url')
            if image_url and image_url.startswith('http'):
                print(f"⚠ Using preview URL (may have watermark): {image_url[:100]}...")
                return image_url
            return None
        
        print(f"📥 Getting download URL for image stock_item_id: {stock_item_id}")
        # Get download URL (no watermark) using the download API
        download_url = get_image_download_url_storyblocks(stock_item_id)
        
        if download_url:
            print(f"✓ Selected Storyblocks image: {best_image.get('title', 'Untitled')}")
            print(f"✓ Using download URL (no watermark)")
            return download_url
        else:
            # Fallback to preview URL if download API fails
            print(f"⚠ Download API failed, falling back to preview URL")
            image_url = best_image.get('preview_url') or best_image.get('url')
            if image_url and image_url.startswith('http'):
                return image_url
            return None
        
    except Exception as e:
        print(f"Error searching Storyblocks for image: {str(e)}")
        return None

def search_video_storyblocks(query, duration=None):
    """Search for videos using Storyblocks API"""
    print(f"Searching Storyblocks for video with query: {query} and duration: {duration}")
    
    if duration is None:
        duration = 5
    else:
        try:
            duration = min(30, float(duration))
        except Exception:
            duration = 5
    
    # Get API credentials
    STORYBLOCKS_PUBLIC_KEY = os.environ.get('STORYBLOCKS_PUBLIC_KEY')
    STORYBLOCKS_PRIVATE_KEY = os.environ.get('STORYBLOCKS_PRIVATE_KEY')
    
    if not STORYBLOCKS_PUBLIC_KEY or not STORYBLOCKS_PRIVATE_KEY:
        raise Exception("STORYBLOCKS_PUBLIC_KEY and STORYBLOCKS_PRIVATE_KEY not found")
    
    if not query or not query.strip():
        print("❌ No meaningful search query provided")
        return None
    
    # Clean up the query
    words = query.strip().split()
    unique_words = []
    seen_words = set()
    
    for word in words:
        word_clean = word.strip('.,!?;:')
        if word_clean and len(word_clean) > 1 and word_clean.lower() not in seen_words:
            unique_words.append(word_clean)
            seen_words.add(word_clean.lower())
    
    final_query = ' '.join(unique_words[:12])
    
    print(f"  🎬 Enhanced Storyblocks video search query: '{final_query}' (from query: '{query}')")
    
    # Set up authentication
    resource = '/api/v2/videos/search'
    expires = int(time.time()) + 300
    hmac_signature = generate_hmac_signature(resource, expires, STORYBLOCKS_PRIVATE_KEY)
    
    params = {
        'APIKEY': STORYBLOCKS_PUBLIC_KEY,
        'EXPIRES': expires,
        'HMAC': hmac_signature,
        'keywords': final_query,
        'page': 1,
        'num_results': 20,
        'duration_min': 1,
        'duration_max': 30,
        'format': 'mp4',
        'resolution': 'hd',
        'user_id': 'test_user',
        'project_id': 'test_project'
    }
    
    try:
        response = requests.get(
            'https://api.storyblocks.com/api/v2/videos/search',
            params=params,
            timeout=30
        )
        
        if response.status_code != 200:
            print(f"Storyblocks API error: {response.status_code} - {response.text}")
            raise Exception(f"Storyblocks API error: {response.status_code} - {response.text}")
            
        data = response.json()
        videos = data.get('results', [])
        
        if not videos:
            print(f"No videos found for query: {final_query}")
            return None
        
        # Select best video (first result for now)
        best_video = videos[0]
        
        # Extract stock_item_id to get download URL (no watermark)
        stock_item_id = best_video.get('id') or best_video.get('stock_item_id') or best_video.get('stockItemId')
        
        if not stock_item_id:
            print(f"⚠ No stock_item_id found in video result")
            # Fallback to preview URL if stock_item_id not available
            preview_urls = best_video.get('preview_urls', {})
            video_url = None
            for quality in ['_720p', '_480p', '_360p', '_180p']:
                if quality in preview_urls and preview_urls[quality]:
                    video_url = preview_urls[quality]
                    break
            if video_url and video_url.startswith('http'):
                print(f"⚠ Using preview URL (may have watermark): {video_url[:100]}...")
                return video_url
            return None
        
        print(f"📥 Getting download URL for video stock_item_id: {stock_item_id}")
        # Get download URL (no watermark) using the download API
        download_url = get_video_download_url_storyblocks(stock_item_id)
        
        if download_url:
            print(f"✓ Selected Storyblocks video: {best_video.get('title', 'Untitled')}")
            print(f"✓ Using download URL (no watermark)")
            return download_url
        else:
            # Fallback to preview URL if download API fails
            print(f"⚠ Download API failed, falling back to preview URL")
            preview_urls = best_video.get('preview_urls', {})
            video_url = None
            for quality in ['_720p', '_480p', '_360p', '_180p']:
                if quality in preview_urls and preview_urls[quality]:
                    video_url = preview_urls[quality]
                    break
            if video_url and video_url.startswith('http'):
                return video_url
            return None
        
    except Exception as e:
        print(f"Error searching Storyblocks for video: {str(e)}")
        return None

def get_image_download_url_storyblocks(stock_item_id):
    """Get download URL for a Storyblocks image without watermark"""
    STORYBLOCKS_PUBLIC_KEY = os.environ.get('STORYBLOCKS_PUBLIC_KEY')
    STORYBLOCKS_PRIVATE_KEY = os.environ.get('STORYBLOCKS_PRIVATE_KEY')
    
    if not STORYBLOCKS_PUBLIC_KEY or not STORYBLOCKS_PRIVATE_KEY:
        raise Exception("STORYBLOCKS_PUBLIC_KEY and STORYBLOCKS_PRIVATE_KEY not found")
    
    resource = f'/api/v2/images/stock-item/download/{stock_item_id}'
    expires = int(time.time()) + 300
    hmac_signature = generate_hmac_signature(resource, expires, STORYBLOCKS_PRIVATE_KEY)
    
    params = {
        'APIKEY': STORYBLOCKS_PUBLIC_KEY,
        'EXPIRES': expires,
        'HMAC': hmac_signature,
        'user_id': 'test_user',
        'project_id': 'test_project'
    }
    
    try:
        print(f"📥 Fetching download URL for image stock_item_id: {stock_item_id}")
        response = requests.get(
            f'https://api.storyblocks.com{resource}',
            params=params,
            timeout=30
        )
        
        if response.status_code != 200:
            print(f"❌ Error fetching download URL: {response.status_code} - {response.text}")
            return None
        
        data = response.json()
        
        # Extract image formats (JPG, PNG, etc.)
        image_formats = data.get('JPG', {}) or data.get('PNG', {}) or {}
        
        if not image_formats:
            # Try to get any available format
            for format_key in ['JPG', 'PNG', 'WEBP']:
                if format_key in data:
                    image_formats = data[format_key]
                    break
        
        if not image_formats:
            print("❌ No image formats available")
            return None
        
        # Prefer higher resolution
        quality_order = ['_hd', '_large', '_medium', '_small', 'hd', 'large', 'medium', 'small']
        download_url = None
        
        for quality in quality_order:
            if quality in image_formats:
                download_url = image_formats[quality]
                print(f"✅ Got image download URL at quality: {quality}")
                return download_url
        
        # If no matching quality, use first available
        if image_formats:
            download_url = list(image_formats.values())[0]
            print(f"✅ Got image download URL")
            return download_url
        
        return None
            
    except Exception as e:
        print(f"❌ Error getting image download URL: {str(e)}")
        return None

def get_video_download_url_storyblocks(stock_item_id):
    """Get download URL for a Storyblocks video without watermark"""
    STORYBLOCKS_PUBLIC_KEY = os.environ.get('STORYBLOCKS_PUBLIC_KEY')
    STORYBLOCKS_PRIVATE_KEY = os.environ.get('STORYBLOCKS_PRIVATE_KEY')
    
    if not STORYBLOCKS_PUBLIC_KEY or not STORYBLOCKS_PRIVATE_KEY:
        raise Exception("STORYBLOCKS_PUBLIC_KEY and STORYBLOCKS_PRIVATE_KEY not found")
    
    resource = f'/api/v2/videos/stock-item/download/{stock_item_id}'
    expires = int(time.time()) + 300
    hmac_signature = generate_hmac_signature(resource, expires, STORYBLOCKS_PRIVATE_KEY)
    
    params = {
        'APIKEY': STORYBLOCKS_PUBLIC_KEY,
        'EXPIRES': expires,
        'HMAC': hmac_signature,
        'user_id': 'test_user',
        'project_id': 'test_project'
    }
    
    try:
        print(f"📥 Fetching download URL for video stock_item_id: {stock_item_id}")
        response = requests.get(
            f'https://api.storyblocks.com{resource}',
            params=params,
            timeout=30
        )
        
        if response.status_code != 200:
            print(f"❌ Error fetching download URL: {response.status_code} - {response.text}")
            return None
        
        data = response.json()
        
        # Extract MP4 formats
        mp4_formats = data.get('MP4', {})
        
        if not mp4_formats:
            print("❌ No MP4 formats available")
            return None
        
        # Prefer lower quality for faster processing
        quality_order = ['_720p', '_480p', '_360p', '_1080p', '_2160p']
        download_url = None
        
        for quality in quality_order:
            if quality in mp4_formats:
                download_url = mp4_formats[quality]
                print(f"✅ Got video download URL at quality: {quality}")
                return download_url
        
        # If no matching quality, use first available
        if mp4_formats:
            download_url = list(mp4_formats.values())[0]
            print(f"✅ Got video download URL")
            return download_url
        
        return None
            
    except Exception as e:
        print(f"❌ Error getting video download URL: {str(e)}")
        return None

def analyze_prompt_with_openai(prompt):
    """
    Analyze natural language prompt using OpenAI to:
    1. Generate optimized Storyblocks search query
    2. Determine asset type (image/video) based on prompt context
    """
    try:
        # Get OpenAI API key
        api_key = os.environ.get('OPENAI_API_KEY') or os.environ.get('OPENAI_KEY')
        if not api_key:
            print("⚠ OpenAI API key not found, using fallback heuristics")
            return _fallback_prompt_analysis(prompt)
        
        client = OpenAI(api_key=api_key)
        
        system_prompt = """You are an expert at analyzing natural language prompts for stock media search. 
Your task is to:
1. Extract the most relevant search keywords from the prompt (2-4 key terms)
2. Determine if the prompt suggests a static image or a video with motion

IMPORTANT: If the prompt explicitly mentions "image of X" or "picture of X", extract X as the query and set mode to "image".
If the prompt mentions "video of X" or "footage of X", extract X as the query and set mode to "video".

Return your response as JSON with:
- "query": optimized search query (2-4 keywords, extracted from the prompt)
- "mode": "image" or "video" based on explicit mentions or whether the prompt suggests motion/action or static scene

Examples:
- "image of eiffel tower" -> {"query": "eiffel tower", "mode": "image"}
- "picture of sunset" -> {"query": "sunset", "mode": "image"}
- "video of traffic" -> {"query": "traffic", "mode": "video"}
- "beautiful sunset over ocean" -> {"query": "sunset ocean", "mode": "image"}
- "moving traffic in city" -> {"query": "city traffic", "mode": "video"}
- "eiffel tower at night" -> {"query": "eiffel tower night", "mode": "image"}
- "flowing waterfall" -> {"query": "waterfall", "mode": "video"}"""

        user_prompt = f"Analyze this prompt and generate search query + determine mode: {prompt}"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        print(f"🤖 Analyzing prompt with OpenAI: '{prompt}'")
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.7
        )
        
        result = json.loads(response.choices[0].message.content)
        search_query = result.get('query', prompt.strip())
        mode = result.get('mode', 'auto')
        
        print(f"   ✅ Generated query: '{search_query}'")
        print(f"   ✅ Detected mode: {mode}")
        
        return search_query, mode
        
    except Exception as e:
        print(f"⚠ OpenAI analysis failed: {e}, using fallback")
        return _fallback_prompt_analysis(prompt)

def _fallback_prompt_analysis(prompt):
    """Fallback heuristic analysis if OpenAI fails"""
    print(f"🤖 Using fallback analysis for prompt: '{prompt}'")
    
    prompt_lower = prompt.lower()
    
    # Check for explicit "image of X" or "picture of X" patterns
    image_pattern = re.search(r'(?:image|picture|photo|photograph)\s+of\s+(.+)', prompt_lower)
    video_pattern = re.search(r'(?:video|footage|clip)\s+of\s+(.+)', prompt_lower)
    
    if image_pattern:
        # Extract query after "image of" or "picture of"
        search_query = image_pattern.group(1).strip()
        mode = 'image'
        print(f"   Detected pattern: 'image of X' -> query: '{search_query}', mode: image")
        return search_query, mode
    
    if video_pattern:
        # Extract query after "video of" or "footage of"
        search_query = video_pattern.group(1).strip()
        mode = 'video'
        print(f"   Detected pattern: 'video of X' -> query: '{search_query}', mode: video")
        return search_query, mode
    
    # Fallback to keyword-based detection
    motion_keywords = ['moving', 'motion', 'traffic', 'flowing', 'animated', 'dynamic', 'action', 'running', 'walking', 'falling', 'spinning']
    static_keywords = ['static', 'still', 'photo', 'picture', 'image', 'photograph', 'landscape', 'view']
    
    has_motion = any(keyword in prompt_lower for keyword in motion_keywords)
    has_static = any(keyword in prompt_lower for keyword in static_keywords)
    
    if has_motion and not has_static:
        mode = 'video'
    elif has_static and not has_motion:
        mode = 'image'
    else:
        mode = 'auto'
    
    # Extract key words (simple approach)
    words = prompt.strip().split()
    # Remove common words and keep meaningful ones
    stop_words = {'a', 'an', 'the', 'of', 'over', 'at', 'in', 'on', 'with', 'for', 'to', 'and', 'or', 'but'}
    search_query = ' '.join([w for w in words if w.lower() not in stop_words and len(w) > 2])[:50]
    
    if not search_query:
        search_query = prompt.strip()
    
    print(f"   Generated query: '{search_query}'")
    print(f"   Detected mode: {mode}")
    
    return search_query, mode

def download_storyblocks_asset(url, output_path):
    """Download asset from Storyblocks URL"""
    try:
        print(f"Downloading Storyblocks asset from: {url}")
        response = requests.get(url, timeout=60, stream=True)
        response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        print(f"✓ Downloaded Storyblocks asset to: {output_path}")
        return True
    except Exception as e:
        print(f"Error downloading Storyblocks asset: {str(e)}")
        return False

