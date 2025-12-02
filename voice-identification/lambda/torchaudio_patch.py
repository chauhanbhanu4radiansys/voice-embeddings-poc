"""
Patch for torchaudio compatibility with SpeechBrain.
SpeechBrain expects torchaudio.list_audio_backends() which was removed in newer torchaudio versions.
This patch adds the missing function before SpeechBrain imports it.
"""
import torchaudio

# Define the function first
def list_audio_backends():
    """Return available audio backends."""
    # soundfile is the most common backend and works with librosa
    return ['soundfile']

# Check if list_audio_backends exists, if not add it
if not hasattr(torchaudio, 'list_audio_backends'):
    # Add the function to torchaudio module
    torchaudio.list_audio_backends = list_audio_backends

# Also patch speechbrain's internal module if it's already imported
try:
    import speechbrain.utils.torch_audio_backend as tab
    if not hasattr(tab, 'list_audio_backends') or not callable(getattr(tab, 'list_audio_backends', None)):
        tab.list_audio_backends = list_audio_backends
except ImportError:
    # SpeechBrain not imported yet, that's fine
    pass

