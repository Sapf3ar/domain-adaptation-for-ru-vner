"""Image preprocessing and Qwen chat inputs shared by training and inference."""

PATCH = 32
NO_THINKING = {"enable_thinking": False}


def user_message(text: str, pages: int) -> list[dict]:
    content = [{"type": "image"} for _ in range(pages)]
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def size_image(path: str, max_pixels: int):
    """Open, cap total pixels, snap both sides to the visual-token grid (training, serving, RL)."""
    from PIL import Image

    with Image.open(path) as source:
        im = source.convert("RGB")
    if max_pixels and im.width * im.height > max_pixels:
        scale = (max_pixels / (im.width * im.height)) ** 0.5
        im = im.resize(
            (max(PATCH, int(im.width * scale)), max(PATCH, int(im.height * scale))), Image.LANCZOS
        )
    w = max(PATCH, round(im.width / PATCH) * PATCH)
    h = max(PATCH, round(im.height / PATCH) * PATCH)
    return im if (w, h) == im.size else im.resize((w, h), Image.LANCZOS)
