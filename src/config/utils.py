import pandas as pd
from pathlib import Path

# Cutsom files
from config.constants import SOURCE_DATASET_NAME_MAP
# ------------------
# Util functions
# ------------------

def ensure_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]

def append_code(existing, code):
    values = ensure_list(existing)
    if code not in values:
        values.append(code)
    return values


def is_valid(errors):
    return len(errors) == 0


def merge_dataset(*dfs):
    return pd.concat(dfs, ignore_index=True)

# - - - 
# Error code 
# - - -
def remove_error_codes(errors, error_codes_to_remove):
    errors = ensure_list(errors)
    error_codes_to_remove = set(ensure_list(error_codes_to_remove))
    return [err for err in errors if err not in error_codes_to_remove]

def compute_image_is_valid(errors, non_fatal_errors=None):
    errors = set(ensure_list(errors))
    non_fatal_errors = set(non_fatal_errors or [])
    fatal_errors = errors - non_fatal_errors
    return len(fatal_errors) == 0

# - - -
# Fixes
# - - -

def build_key_mask(df, row, key_cols=('image_name', 'source_dataset')):
    mask = pd.Series(True, index=df.index)

    for col in key_cols:
        if col not in df.columns:
            continue

        value = row.get(col)
        if pd.isna(value):
            continue

        mask &= (df[col] == value)

    return mask

def get_image_path_from_label(label_path, images_path):
    image_name = label_path.stem
    image_path = Path(images_path) / f'{image_name}.jpg'

    if image_path.exists():
        return image_path

    return None

#-----
# normalize
#----

def normalize_source_dataset(source_dataset, source_dataset_name_map=None):
    '''
    Convert source_dataset to one string key
    '''
    if source_dataset_name_map is None:
        source_dataset_name_map = SOURCE_DATASET_NAME_MAP

    if source_dataset is None:
        return None

    if isinstance(source_dataset, (list, tuple)):
        if len(source_dataset) == 0:
            return None
        source_dataset = source_dataset[0]

    if pd.isna(source_dataset):
        return None

    source_dataset = str(source_dataset).strip()
    return source_dataset_name_map.get(source_dataset, source_dataset)

def build_jpg_image_name(image_name, source_dataset):
    source_dataset = normalize_source_dataset(source_dataset)
    return f'{source_dataset}__{image_name}.jpg'
