import numpy as np, hashlib
def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    metadata = f"{array.dtype}|{array.shape}".encode("utf-8")
    return sha256_bytes(metadata + array.tobytes())
