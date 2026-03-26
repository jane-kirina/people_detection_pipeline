from pathlib import Path

UNKNOWN_CLASS_ID = -1

# -------------
#   Import of dataset
# -------------

# Path for all datasets/images/yolo files/etc
DATASET_PATH = Path('../dataset')

# Path for datasets
IMAGE_1_PATH = DATASET_PATH / 'ds_part1' / 'data'
LABELS_1_PATH = DATASET_PATH / 'ds_part1' / 'labels.json'

IMAGE_2_PATH = DATASET_PATH / 'ds_part2' / 'data'
LABELS_2_PATH = DATASET_PATH / 'ds_part2' / 'labels.xml'


def get_formats_of_images(img_path: Path) -> list: # FORMATS_OF_IMAGES
    # FORMATS_OF_IMAGES constant
    formats = {p.suffix for p in img_path.iterdir() if p.is_file()}
    return sorted([fmt for fmt in formats if fmt != ''])

# Paths after cleaning dataset
IMAGE_CLEAN_PATH = DATASET_PATH / 'dataset_jpg'
YOLO_LABELS_CLEAN_PATH = DATASET_PATH / 'yolo_files'
REPORT_CLEAN_PATH = DATASET_PATH / 'data_quality_report.json'

SOURCE_DATASET_FOLDERS = {
    'ds_part1': IMAGE_1_PATH,
    'ds_part2': IMAGE_2_PATH,
}

SOURCE_DATASET_NAME_MAP = {
    'labels.json': 'ds_part1',
    'labels.xml': 'ds_part2',
}

IMAGES_JPG_PATH = DATASET_PATH / 'dataset_jpg'
YOLO_FILES_PATH = DATASET_PATH / 'yolo_files'

# For model
MODEL_NAME = 'yolov8n.pt'
TARGET_SPLIT = 'test'

MODEL_CLASS_TO_TARGET_CLASS = {
    'person': 0,
    'pet': 1,
    # 'car': 2
}


# -------------
#   label/pther standatization
# -------------
# label standatization
CLASS_MAPPING = {
    'person': '0',
    'pet': '1',
    'car': '2',
    'human': '0',
    'vehicle': '2'
}

# Default values standatization
SOURCE_DEFAULTS = {
    'json': {
        'iscrowd': 0,
        'occluded': -1
    },
    'xml': {
        'iscrowd': 0,
        'occluded': -1
    }
}

# -------------
#   Error_codes: image, annotation and dataset errors
# -------------
ERROR_CODES = {
    'image_errors': {
        'fmt_mismatch': 'format_mismatch',
        'size_mismatch': 'image_size_mismatch',
        'missing': 'missing_image',
        'corrupted': 'corrupted_image',
        'invalid': 'empty_or_invalid_image',
        'unsupported_fmt': 'unsupported_format',
        'dead_pxls_row': 'possible_dead_pixels_black_row',
        'dead_pxls_col': 'possible_dead_pixels_black_column'
    },
    'annotation_errors': {
        'missing_bbox': 'missing_bbox_coordinates',
        'bbox_outside': 'bbox_outside_image',
        'invalid_y':'invalid_y_order',
        'invalid_x':'invalid_x_order',
        'zero_area_bbox': 'zero_area_bbox',
        'neg_coords': 'negative_coordinates',
        'unknown_class': 'unknown_class'
    },
    'dataset_errors':{
        'ann_without_img': 'annotation_without_image',
        'img_without_ann': 'image_without_annotation'
    }
}



# -------------
#   SCHEMA
# -------------


# Common schema for all format of annotations
COMMON_SCHEMA = [
    'annotation_id',
    # original image metadata
    'image_name',
    # - original format of image
    'image_original_format',
    # - format of images after conversion
    'image_current_format',
    'image_filename',
    'image_path',
    
    'image_width',
    'image_height',

    # annotation label
    'class_id',

    # for xml will be calculate
    'area',

    # raw annotation points (polygon or bbox corners)
    'points',

    # bounding box coordinates (will be computed from points)
    'x_min',
    'y_min',
    'x_max',
    'y_max',
    
    # short error message if annotation is broken
    'validation_error',

    # annotation attributes
    'iscrowd',

    # present only in XML, for JSON it will be set to -1 (unknown)
    'occluded',

    # dataset metadata
    'source_dataset',
    'source_format'
]


# Common schema for image validation dataset
IMAGE_VALIDATION_SCHEMA = [
    # Metadata of image
    'image_name',
    'image_filename',

    # Old/new values, what declared in annotation and what on the disk
    'image_path_declared',
    'image_path_resolved',
    'image_original_format',
    'image_current_format',
    'image_width_declared',
    'image_height_declared',
    'image_width_actual',
    'image_height_actual',

    # Results of alidation
    'image_exists',
    'image_opened',

    # Metadata of image
    'source_dataset',
    'source_format',

    # Validation
    'validation_error',
    'image_is_valid'
]

# Schema for report dataset with possible values
DATA_QUALITY_REPORT_SCHEMA = [
    # record identity
    'report_id',
    'event_type',       # 'error' | 'fix' | 'warning'
    'level',            # 'image' | 'annotation' | 'consistency' | 'dataset' ('dataset' as a default value)
    'issue_name',       # name or error: missing_image, corrupted_image, etc

    # solution/status of error
    'status',           # 'fixed' | 'dropped' | 'warning' | 'kept' | 'unresolved' ('unresolved' as a default value)

    # metadata
    'source_dataset',   # 'json_dataset' | 'xml_dataset' | 'merged' (values for this project)
    'source_format',    # 'json' | 'xml' (values for this project)

    # object data
    'image_name',
    'image_filename',
    'image_path',
    'annotation_id',

    # expected vs actual / old vs new
    'field_name',
    'old_value',
    'new_value',
    'expected_value',
    'actual_value',

    # bbox
    'class_id',
    'x_min',
    'y_min',
    'x_max',
    'y_max',

    # for extra  information
    'details',
    'recommended_action'
]










