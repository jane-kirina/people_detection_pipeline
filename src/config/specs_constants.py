'''
Specs describe what to do for a specific error type 
(how to detect it, what actions to generate, and how to update data and report it), 
while the engine handles how to execute those steps

The idea is next: to add new fix you need just add new SPEC. It will contain all information for fix. 
A little difficult to understand, maybe overengineering, but it works and you can use it again for other datasets

They contain the essential information to get rid of the error:
- type error
- how to fix it(row_to_actions)
- what rows to modify in annotation and image validation df
- what and how to add to report table
---
NAME_OF_PROBLEM_SPEC = {
    # required fields to run functions without errors
    'name' - error_code
    'target_errors' - list with all error_codes that goes with this fix

    'row_to_actions' - callable function to apply fix

    # optional fields
    'ann_mode' - How to modify annotation_df: update | drop | None(warning)
    'image_validation_mode' - How to modify image_validation_df: update | drop | None(warning)

    'ann_fields_map' - mapping: ann_df_column -> fix_df_column
        Example:
            {
                'image_path': 'new_path',
                'image_filename': 'new_filename'
            }

    'image_validation_fields_map' - same as ann_fields_map but for image_validation_df

    'remove_errors_after_apply': Error codes to remove from `validation_error` after fix
    'report_id_prefix' - Prefix used to generate report_id in report table
}
'''
# Custom
from config.constants import ERROR_CODES
import fix.dataset_fixer as dataset_fixer
import fix.image_fixer as img_fixer 
import fix.label_fixes as label_fixer 

# -------------
#   Images specs fixes
# -------------
FORMAT_MISMATCH_SPEC = {
    'name': 'format_mismatch_fix',
    'target_errors': [ERROR_CODES['image_errors']['fmt_mismatch']],

    'row_to_actions': img_fixer.row_to_format_mismatch_action,

    'ann_mode': 'update',
    'image_validation_mode': 'update',

    # ann_df fields
    'ann_fields_map': {
        'image_path': 'new_path',
        'image_filename': 'new_filename',
        'image_current_format': 'new_format',
    },

    # image_validation_df fields
    'image_validation_fields_map': {
        'image_path_declared': 'new_path',
        'image_path_resolved': 'new_path',
        'image_filename': 'new_filename',
        'image_current_format': 'new_format',
    },

    'remove_errors_after_apply': [ERROR_CODES['image_errors']['fmt_mismatch']],
    'report_id_prefix': 'img_fmt_fix',
    
    'details': 'Image exists on disk but with a different extension than in annotation metadata',
    'recommended_action': 'Changed file format and update metadata'
}

INVALID_IMAGE_REMOVE_SPEC = {
    'name': 'invalid_image_remove',
    'target_errors': [
        ERROR_CODES['image_errors']['corrupted'],
        ERROR_CODES['image_errors']['invalid'],
        ERROR_CODES['image_errors']['missing']
    ],

    'row_to_actions': img_fixer.row_to_invalid_image_remove_actions,

    'ann_mode': 'drop',
    'image_validation_mode': 'drop',

    'report_id_prefix': 'img_invalid_remove',
    'details': 'Image file is missing and all related rows were removed from dataset',
    'recommended_action': 'Drop image and annotations from dataset'
}

DEAD_PIXEL_WARNING_SPEC = {
    'name': 'dead_pixel_warning',
    'target_errors': [
        ERROR_CODES['image_errors']['dead_pxls_row'],
        ERROR_CODES['image_errors']['dead_pxls_col'],
    ],

    'row_to_actions': img_fixer.row_to_dead_pixel_warning_action,

    'ann_mode': None,
    'image_validation_mode': None,

    'report_id_prefix': 'dead_pixel_warn',
    'details': 'Image may contain possible dead pixels',
    'recommended_action': 'Review image manually before training'
}

# -------------
#   Label specs fixes
# -------------
BBOX_OUTSIDE_FIX_SPEC = {
    'name': 'bbox_outside_fix',
    'target_errors': [ERROR_CODES['annotation_errors']['bbox_outside']],

    'row_to_actions': label_fixer.row_to_bbox_outside_fix_action,

    'ann_mode': 'update',
    'ann_fields_map': {
        'x_min': 'new_x_min',
        'y_min': 'new_y_min',
        'x_max': 'new_x_max',
        'y_max': 'new_y_max',
    },

    'remove_errors_after_apply': [ERROR_CODES['annotation_errors']['bbox_outside']],
    'report_id_prefix': 'bbox_outside_fix',
    'key_cols': ('annotation_id', 'source_dataset'),

    'details': 'Bounding box coordinates were outside image boundaries',
    'recommended_action': 'Clipped bbox coordinates to image size'
}

NEGATIVE_COORDS_FIX_SPEC = {
    'name': 'negative_coordinates_fix',
    'target_errors': [ERROR_CODES['annotation_errors']['neg_coords']],

    'row_to_actions': label_fixer.row_to_negative_coords_fix_action,

    'ann_mode': 'update',
    'ann_fields_map': {
        'x_min': 'new_x_min',
        'y_min': 'new_y_min',
        'x_max': 'new_x_max',
        'y_max': 'new_y_max',
    },

    'remove_errors_after_apply': [ERROR_CODES['annotation_errors']['neg_coords']],
    'report_id_prefix': 'neg_coords_fix',
    'key_cols': ('annotation_id', 'source_dataset'),

    'details': 'Bounding box contains negative coordinates',
    'recommended_action': 'Replaced negative coordinates with zero'
}

UNKNOWN_CLASS_WARNING_SPEC = {
    'name': 'unknown_class_warning',
    'target_errors': [ERROR_CODES['annotation_errors']['unknown_class']],

    'row_to_actions': label_fixer.row_to_unknown_class_warning_action,

    'ann_mode': None,

    'report_id_prefix': 'unknown_class_warn',
    'key_cols': ('annotation_id', 'source_dataset'),

    'details': 'Annotation contains unknown class',
    'recommended_action': 'Review class mapping manually before training'
}

ZERO_AREA_BBOX_REMOVE_SPEC = {
    'name': 'zero_area_bbox',
    'target_errors': [ERROR_CODES['annotation_errors']['zero_area_bbox']],

    'row_to_actions': label_fixer.row_to_zero_area_bbox_remove_action,

    'ann_mode': 'drop',
    'image_validation_mode': 'drop',

    'report_id_prefix': 'zero_area_bbox',
    'details': 'Annotation has zero-area bounding box',
    'recommended_action': 'Remove annotation row from dataset'
}


# -------------
#   Dataset specs fixes
# -------------
ANN_WITHOUT_IMAGE_REMOVE_SPEC = { # TODO add error_code
    'name': 'annotation_without_image_remove',

    'row_to_actions': dataset_fixer.row_to_ann_without_image_remove_action,

    'ann_mode': 'drop',
    'image_validation_mode': None,

    'ann_key_cols': ('annotation_id', 'source_dataset'),

    'report_id_prefix': 'ann_wo_img',
    'details': 'Annotation has no matching image in dataset',
    'recommended_action': 'Remove annotation row from dataset'
}

IMAGE_WITHOUT_ANNOTATION_SPEC = { # TODO add error_code
    'name': 'image_without_annotation_mark',

    'row_to_actions': dataset_fixer.row_to_image_without_annotation_action,

    'ann_mode': None,
    'image_validation_mode': 'update',

    'image_validation_fields_map': {
        'has_annotation': 'has_annotation_new',
    },

    'image_validation_key_cols': ('image_name', 'source_dataset'),

    'report_id_prefix': 'img_wo_ann',
    'details': 'Image has no annotation and is kept as a negative sample',
    'recommended_action': 'Keep image and mark has_annotation=False'
}