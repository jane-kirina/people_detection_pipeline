from pathlib import Path
import pandas as pd
import numpy as np
from PIL import (Image, UnidentifiedImageError)

# Cutsom files
from config.specs_constants import (ERROR_CODES, IMAGE_VALIDATION_SCHEMA)
from config.utils import (ensure_list, is_valid, append_code)
from config.image_manipulation import (resolve_image_path, normalize_extension)

# ------------------
# image manipulation
# ------------------

def safe_image_open(image_path):
    try:
        with Image.open(image_path) as img:
            img.load()
            width, height = img.size
            image_array = np.array(img)

        return {
            'opened': True,
            'width': width,
            'height': height,
            'format': Path(image_path).suffix.lower(),
            'array': image_array,
            'error': None
        }

    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return {
            'opened': False,
            'width': None,
            'height': None,
            'format': Path(image_path).suffix.lower(),
            'array': None,
            'error': ERROR_CODES['image_errors']['corrupted']
        }

# ------------------
# Validation checks
# ------------------

def validate_image_existence(path):
    return Path(path).exists()

def validate_image_format(expected_format, real_format, errors, formats_of_images):
    expected_format = normalize_extension(expected_format)
    real_format = normalize_extension(real_format)
    allowed_formats = {normalize_extension(fmt) for fmt in formats_of_images}

    if real_format is None:
        return errors

    if real_format not in allowed_formats:
        errors = append_code(errors, ERROR_CODES['image_errors']['unsupported_fmt'])

    if expected_format and real_format and expected_format != real_format:
        errors = append_code(errors, ERROR_CODES['image_errors']['fmt_mismatch'])

    return errors

def validate_image_size(dw, dh, aw, ah, errors):
    if aw is None or ah is None:
        return errors

    if aw <= 0 or ah <= 0:
        return append_code(errors, ERROR_CODES['image_errors']['invalid'])

    if dw != aw or dh != ah:
        return append_code(errors, ERROR_CODES['image_errors']['size_mismatch'])

    return errors

# possible dead pixels black validation
def has_black_row(image_array):
    '''
    Returns True if at least one full row is completely black
    '''
    if image_array is None or image_array.size == 0:
        return False

    if image_array.ndim == 2:
        return np.any(np.all(image_array == 0, axis=1))

    if image_array.ndim == 3:
        return np.any(np.all(image_array == 0, axis=(1, 2)))

    return False


def has_black_column(image_array):
    '''
    Returns True if at least one full column is completely black
    '''
    if image_array is None or image_array.size == 0:
        return False

    if image_array.ndim == 2:
        return np.any(np.all(image_array == 0, axis=0))

    if image_array.ndim == 3:
        return np.any(np.all(image_array == 0, axis=(0, 2)))

    return False


def is_empty_or_invalid_array(image_array):
    '''
    Detects obviously invalid image content
    '''
    if image_array is None:
        return True

    if image_array.size == 0:
        return True

    if image_array.ndim not in (2, 3):
        return True

    return False


def validate_image_content(image_array, errors):
    '''
    Content-based checks after successful image open
    '''
    if is_empty_or_invalid_array(image_array):
        return append_code(errors, ERROR_CODES['image_errors']['invalid'])

    if has_black_row(image_array):
        errors = append_code(errors, ERROR_CODES['image_errors']['dead_pxls_row'])

    if has_black_column(image_array):
        errors = append_code(errors, ERROR_CODES['image_errors']['dead_pxls_col'])

    return errors


# ------------------
# Build the result to df
# ------------------

# Build the result to df
def build_image_result(
    row,
    *,
    image_exists,
    image_opened,
    validation_error,
    image_path_resolved=None,
    actual_format=None,
    actual_width=None,
    actual_height=None
):

    image_path_declared = Path(row['image_path_declared'])

    if image_path_resolved is None:
        image_path_resolved = resolve_image_path(image_path_declared)

    validation_error = ensure_list(validation_error)

    return {
        'image_name': row['image_name'],
        'image_filename': row['image_filename'],
        'image_path_declared': image_path_declared,
        'image_path_resolved': image_path_resolved,

        'image_original_format': row['image_original_format'],
        'image_current_format': actual_format or Path(image_path_resolved).suffix.lower(),
        
        'image_width_declared': row['image_width_declared'],
        'image_height_declared': row['image_height_declared'],
        'image_width_actual': actual_width,
        'image_height_actual': actual_height,
        'image_exists': image_exists,
        'image_opened': image_opened,
        'source_dataset': row['source_dataset'],
        'source_format': row['source_format'],
        'validation_error': validation_error,
        'image_is_valid': is_valid(validation_error)
    }

def extract_image_row_context(row):
    image_path_declared = Path(row['image_path_declared'])
    image_path_resolved = resolve_image_path(image_path_declared)

    return {
        'image_name': row['image_name'],
        'image_filename': row['image_filename'],
        'image_path_declared': image_path_declared,
        'image_path_resolved': image_path_resolved,
        'image_original_format': row['image_original_format'],
        'image_current_format': row['image_current_format'],
        'image_width_declared': row['image_width_declared'],
        'image_height_declared': row['image_height_declared'],
        'source_dataset': row['source_dataset'],
        'source_format': row['source_format']
    }

def extract_unique_images(ann_df):
    required_cols = [
        'image_name',
        'image_filename',
        'image_path',
        'image_original_format',
        'image_current_format',
        'image_width',
        'image_height',
        'source_dataset',
        'source_format'
    ]

    missing_cols = [col for col in required_cols if col not in ann_df.columns]
    if missing_cols:
        raise ValueError(f'ann_df missing required columns: {missing_cols}')

    return (
        ann_df[required_cols]
        .drop_duplicates(subset=['image_name'])
        .rename(columns={
            'image_path': 'image_path_declared',
            'image_width': 'image_width_declared',
            'image_height': 'image_height_declared'
        })
        .reset_index(drop=True)
    )

def validate_single_image(row, FORMATS_OF_IMAGES):
    image_path_declared = Path(row['image_path_declared'])
    image_path_resolved = resolve_image_path(image_path_declared, FORMATS_OF_IMAGES)

    declared_format = row['image_current_format']
    declared_width = row['image_width_declared']
    declared_height = row['image_height_declared']

    errors = []

    exists = validate_image_existence(image_path_resolved)
    if not exists:
        errors = append_code(errors, ERROR_CODES['image_errors']['missing'])
        return build_image_result(
            row,
            image_exists=False,
            image_opened=False,
            validation_error=errors,
            image_path_resolved=image_path_resolved
        )
    
    open_result = safe_image_open(image_path_resolved)
    if not open_result['opened']:
        errors = append_code(errors, open_result['error'])
        return build_image_result(
            row,
            image_exists=True,
            image_opened=False,
            validation_error=errors,
            image_path_resolved=image_path_resolved
        )

    actual_width = open_result['width']
    actual_height = open_result['height']
    actual_format = open_result['format']
    real_format = image_path_resolved.suffix.lower()
    image_array = open_result['array']
    
    errors = validate_image_format(
        expected_format=declared_format,
        real_format=real_format,
        errors=errors,
        formats_of_images=FORMATS_OF_IMAGES
    )
    errors = validate_image_size(declared_width, declared_height, actual_width, actual_height, errors)
    errors = validate_image_content(image_array, errors)

    return build_image_result(
        row,
        image_exists=True,
        image_opened=True,
        validation_error=errors,
        image_path_resolved=image_path_resolved,
        actual_format=actual_format,
        actual_width=actual_width,
        actual_height=actual_height
    )

def validate_images(ann_df, FORMATS_OF_IMAGES):
    '''
    Validate images and return one validation record per image.

    Checks:
    - missing image
    - unsupported format
    - format mismatch
    - empty/invalid image
    - corrupted image
    - image size mismatch
    - possible dead pixels
    '''
    images_df = extract_unique_images(ann_df)

    results = [
        validate_single_image(row, FORMATS_OF_IMAGES)
        for _, row in images_df.iterrows()
    ]

    if not results:
        return pd.DataFrame(columns=IMAGE_VALIDATION_SCHEMA)

    return pd.DataFrame(results)[IMAGE_VALIDATION_SCHEMA]

# ------------------
# Build the result to df
# ------------------



'''
EXAMPLE:
validated_images_json_df[
    validated_images_json_df['validation_error'].apply(
        lambda errs: ERROR_CODES['image_errors']['fmt_mismatch'] in errs
    )
]

'''




