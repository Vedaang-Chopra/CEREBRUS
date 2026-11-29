"""Small image helpers of the post-training data notebook (the store keeps images as JPEG bytes)."""
import io

from PIL import Image


def open_image(data: bytes) -> Image.Image:
    """The stored image bytes as an RGB image."""
    return Image.open(io.BytesIO(data)).convert("RGB")
