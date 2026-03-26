import pandas as pd
from pathlib import Path

def normalize_detected_image_format(pil_format):
    if pd.isna(pil_format):
        return None
    return str(pil_format).lower().strip()

def normalize_extension(value):
    if pd.isna(value):
        return None
    value = str(value).strip().lower()
    if not value.startswith('.'):
        value = f'.{value}'
    return value

def resolve_image_path(image_path_declared, formats_of_images):
    image_path_declared = Path(image_path_declared)

    if image_path_declared.exists():
        return image_path_declared

    parent_dir = image_path_declared.parent
    image_stem = image_path_declared.stem

    allowed_formats = {
        str(fmt).lower() if str(fmt).startswith('.') else f'.{str(fmt).lower()}'
        for fmt in formats_of_images
    }

    for ext in allowed_formats:
        candidate = parent_dir / f'{image_stem}{ext}'
        if candidate.exists():
            return candidate

    return image_path_declared
