# audioop.py
# Lightweight shim so `import audioop` won't crash on hosts that don't include the C extension.
# NOTE: This is a compatibility shim for bots that do NOT use voice features.
# If you later enable voice (play audio), remove this shim and use a proper Python build with audioop.

def _dummy(*args, **kwargs):
    # return a safe default; many discord voice codepaths won't call these if you're not using voice
    return 0

def __getattr__(name):
    # return a dummy function for any attribute access
    return _dummy

# Also provide a few commonly-used names so attribute checks don't fail
def rms(data, width):
    """Return zero RMS (safe default)."""
    return 0

def add(a, b, width):
    return _dummy()

def mul(data, factor, width):
    return _dummy()

def reverse(data, width):
    return data

def lin2lin(data, width, new_width):
    return data
