"""Rule-based image validation before sending to VLM."""

import hashlib
import pathlib
from PIL import Image


class ImageValidationResult:
    def __init__(self):
        self.all_exist: bool = True
        self.all_loadable: bool = True
        self.duplicate_found: bool = False
        self.very_small_image: bool = False
        self.missing_paths: list[str] = []
        self.corrupt_paths: list[str] = []
        self.valid_paths: list[pathlib.Path] = []
        self.image_count: int = 0

    @property
    def has_any_valid_image(self) -> bool:
        return len(self.valid_paths) > 0

    @property
    def risk_flags(self) -> list[str]:
        flags = []
        if self.duplicate_found:
            flags.append("possible_manipulation")
        return flags


def validate_images(image_paths: list[pathlib.Path]) -> ImageValidationResult:
    """
    Perform lightweight rule-based sanity checks on the image file set.
    Returns a result object summarising what is usable.
    """
    result = ImageValidationResult()
    result.image_count = len(image_paths)

    seen_hashes: set[str] = set()

    for path in image_paths:
        if not path.exists():
            result.all_exist = False
            result.missing_paths.append(str(path))
            continue

        try:
            raw = path.read_bytes()
            # Fast duplicate check via MD5 of raw bytes
            h = hashlib.md5(raw).hexdigest()
            if h in seen_hashes:
                result.duplicate_found = True
            seen_hashes.add(h)

            img = Image.open(path)
            img.verify()  # detects corrupt files without loading pixels
            w, h_px = img.size
            if w < 50 or h_px < 50:
                result.very_small_image = True

            result.valid_paths.append(path)
        except Exception:
            result.all_loadable = False
            result.corrupt_paths.append(str(path))

    return result


def load_pil_images(valid_paths: list[pathlib.Path]) -> list[Image.Image]:
    """Open and return PIL Image objects; skip corrupt files silently."""
    images = []
    for path in valid_paths:
        try:
            img = Image.open(path)
            img.load()  # force decode; catches truncated images
            images.append(img)
        except Exception:
            pass  # already flagged in validation step
    return images
