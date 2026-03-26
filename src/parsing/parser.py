import pandas as pd

# Cutsom files
from config.constants import ERROR_CODES
from config.constants import COMMON_SCHEMA

def empty_geometry():
    '''Create an empty geometry structure, if annotation has no bbox/points'''

    return {
        'points': None,
        'x_min': None,
        'y_min': None,
        'x_max': None,
        'y_max': None,
        'area': None
    }

def validate_bbox(x_min, y_min, x_max, y_max, image_width, image_height, label):
    '''Validate bbox coords and label'''

    validation_errors = []

    # Validation: unknown class
    if label == -1:
        validation_errors.append(ERROR_CODES['annotation_errors']['unknown_class'])
        
    # Validation: missing bbox -> no reason to check further -> return validation_errors
    if x_min is None or y_min is None or x_max is None or y_max is None:
        validation_errors.append(ERROR_CODES['annotation_errors']['missing_bbox'])
        return validation_errors

    # Validation: invalid geometry
    if x_max <= x_min:
        validation_errors.append(ERROR_CODES['annotation_errors']['invalid_x'])

    if y_max <= y_min:
        validation_errors.append(ERROR_CODES['annotation_errors']['invalid_y'])

    # Validation: negative coords
    if x_min < 0 or y_min < 0:
        validation_errors.append(ERROR_CODES['annotation_errors']['neg_coords'])

    # Validation: bbox outside image
    if x_max > image_width or y_max > image_height:
        validation_errors.append(ERROR_CODES['annotation_errors']['bbox_outside'])
    
    # If there any errors -> return list with errors
    # Otherwise return empty list(empty list = bbox is valid)
    if len(validation_errors) != 0:
        return validation_errors

    return []

def normalize_label(label_raw, class_mapping):
    '''Normalize raw label into class_id using class_mapping dict(string -> lowercase, strip)'''
    
    if isinstance(label_raw, str):
        label_raw = label_raw.lower().strip()
    return int(class_mapping[label_raw]) if label_raw in class_mapping else -1

def build_common_table(
    *,
    annotation_id,
    image_name,
    image_format,
    image_width,
    image_height,
    class_id,
    area,
    points,
    x_min,
    y_min,
    x_max,
    y_max,
    iscrowd,
    occluded,
    source_dataset,
    source_format,
    path
):
    '''
    Function to standardize annotation format across different label files
    Build unified annotation record according to COMMON_SCHEMA
    '''
    
    validation_error = validate_bbox(
        x_min, y_min, x_max, y_max,
        image_width, image_height,
        class_id
    )

    return {
        'annotation_id': annotation_id,

        # image data
        'image_name': image_name,
        'image_original_format': image_format,
        'image_current_format': image_format,
        'image_filename': image_name + image_format,
        'image_path': path / (image_name + image_format),

        'image_width': image_width,
        'image_height': image_height,

        # annotation data
        'class_id': class_id,
        'area': area,
        'points': points,

        'x_min': x_min,
        'y_min': y_min,
        'x_max': x_max,
        'y_max': y_max,

        'validation_error': validation_error,

        # flags from label files
        'iscrowd': iscrowd,
        'occluded': occluded,

        # metadata
        'source_dataset': source_dataset,
        'source_format': source_format
    }

def normalize_annotation_record(raw_ann, class_mapping, image_dir, source_dataset):
    '''Convert raw annotation dict into normalized format'''

    # normalize class label
    class_id = normalize_label(raw_ann['label_raw'], class_mapping)

    # validate bbox
    validation_error = validate_bbox(
        raw_ann['x_min'],
        raw_ann['y_min'],
        raw_ann['x_max'],
        raw_ann['y_max'],
        raw_ann['image_width'],
        raw_ann['image_height'],
        class_id
    )

    # build filename
    # NOTE: change f'' to f""
    image_filename = f"{raw_ann['image_name']}{raw_ann['image_format']}"

    return {
        'annotation_id': raw_ann['annotation_id'],

        # image data
        'image_name': raw_ann['image_name'],
        'image_original_format': raw_ann['image_format'],
        'image_current_format': raw_ann['image_format'],
        'image_filename': image_filename,
        'image_path': image_dir / image_filename,

        'image_width': raw_ann['image_width'],
        'image_height': raw_ann['image_height'],
        
        # annotation data
        'class_id': class_id,
        'area': raw_ann['area'],
        'points': raw_ann['points'],

        'x_min': raw_ann['x_min'],
        'y_min': raw_ann['y_min'],
        'x_max': raw_ann['x_max'],
        'y_max': raw_ann['y_max'],

        'validation_error': validation_error,
        
        # flags from label files
        'iscrowd': raw_ann['iscrowd'],
        'occluded': raw_ann['occluded'],
        
        # metadata
        'source_dataset': source_dataset,
        'source_format': raw_ann['source_format']
    }

def parse_annotations(raw_annotations, image_dir, source_dataset, class_mapping):
    '''main entry: parse raw annotation to DataFrame according to COMMON_SCHEMA'''

    records = [
        normalize_annotation_record(
            raw_ann=ann,
            class_mapping=class_mapping,
            image_dir=image_dir,
            source_dataset=source_dataset
        )
        for ann in raw_annotations
    ]

    return pd.DataFrame(records)[COMMON_SCHEMA]


