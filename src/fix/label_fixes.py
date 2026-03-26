from pathlib import Path
import pandas as pd

# Cutsom files
import fix.fixer as fixer
from config.specs_constants import (BBOX_OUTSIDE_FIX_SPEC, NEGATIVE_COORDS_FIX_SPEC, UNKNOWN_CLASS_WARNING_SPEC, ZERO_AREA_BBOX_REMOVE_SPEC, ERROR_CODES)


def apply_label_issue_engine(
    ann_df,
    data_quality_report_df,
    spec,
    error_col='validation_error',
    valid_col=None
):
    '''
    Generic engine for update/drop/report-only actions

    spec keys:
        - name
        - target_errors
        - row_to_actions
        - ann_mode: update | drop | None
        - image_validation_mode: update | drop | None
        - ann_fields_map
        - validation_fields_map
        - remove_errors_after_apply
        - report_id_prefix
    '''
    ann_df = ann_df.copy()

    fix_df = fixer.build_fix_df(ann_df, spec, error_col=error_col)

    if fix_df.empty:
        return ann_df, data_quality_report_df, fix_df


    # SIDE NOTE: ideally, we want all ann_mode params in spec to be seperated from the functions(apply_label_issue_engine for example), 
    #            so making it easier to add new modes. For now, due to size of project, a simpler version with if-els will be implemented
    # - apply to ann_df
    if spec.get('ann_mode') == 'update':
        ann_df = fixer.apply_updates_by_action(
            df=ann_df,
            fix_df=fix_df,
            fields_map=spec.get('ann_fields_map', {}),
            key_cols=spec.get('key_cols', ('annotation_id', 'source_dataset'))
        )
        
        remove_errors_after_apply = spec.get('remove_errors_after_apply', [])
        if remove_errors_after_apply:
            ann_df = fixer.cleanup_errors(
                df=ann_df,
                fix_df=fix_df,
                error_codes_to_remove=remove_errors_after_apply,
                error_col=error_col,
                valid_col=valid_col,
                key_cols=spec.get('key_cols', ('annotation_id', 'source_dataset'))
            )

    elif spec.get('ann_mode') == 'drop':
        ann_df = fixer.drop_rows_by_action(
            df=ann_df,
            fix_df=fix_df,
            key_cols=spec.get('key_cols', ('annotation_id', 'source_dataset'))
        )

    # - append report
    data_quality_report_df = fixer.append_actions_to_report(
        data_quality_report_df=data_quality_report_df,
        fix_df=fix_df,
        spec=spec,
        report_id_prefix=spec.get('report_id_prefix', spec['name'])
    )

    return ann_df, data_quality_report_df, fix_df


# -------
# ROW TO ACTION
# -------
def row_to_bbox_outside_fix_action(row): # TODO MOVE CLIP PART OUTSIDE OF FUNCTION - MAKE AS UTIL CLASS
    x_min_new = max(0, min(row['x_min'], row['image_width']))
    y_min_new = max(0, min(row['y_min'], row['image_height']))
    x_max_new = max(0, min(row['x_max'], row['image_width']))
    y_max_new = max(0, min(row['y_max'], row['image_height']))

    if (
        x_min_new == row['x_min'] and
        y_min_new == row['y_min'] and
        x_max_new == row['x_max'] and
        y_max_new == row['y_max']
    ):
        return None

    return {
        'annotation_id': row['annotation_id'],
        'image_name': row.get('image_name'),
        'source_dataset': row.get('source_dataset'),
        'source_format': row.get('source_format'),

        'issue_name': ERROR_CODES['annotation_errors']['bbox_outside'],
        'event_type': 'fix',
        'level': 'annotation',
        'status': 'fixed',

        'old_x_min': row['x_min'],
        'old_y_min': row['y_min'],
        'old_x_max': row['x_max'],
        'old_y_max': row['y_max'],

        'new_x_min': x_min_new,
        'new_y_min': y_min_new,
        'new_x_max': x_max_new,
        'new_y_max': y_max_new,

        'field_name': 'bbox',
        'old_value': (row['x_min'], row['y_min'], row['x_max'], row['y_max']),
        'new_value': (x_min_new, y_min_new, x_max_new, y_max_new),

        'x_min': x_min_new,
        'y_min': y_min_new,
        'x_max': x_max_new,
        'y_max': y_max_new
    }

def row_to_negative_coords_fix_action(row):
    x_min_new = max(0, row['x_min'])
    y_min_new = max(0, row['y_min'])
    x_max_new = max(0, row['x_max'])
    y_max_new = max(0, row['y_max'])

    if (
        x_min_new == row['x_min'] and
        y_min_new == row['y_min'] and
        x_max_new == row['x_max'] and
        y_max_new == row['y_max']
    ):
        return None

    return {
        'annotation_id': row['annotation_id'],
        'image_name': row.get('image_name'),
        'source_dataset': row.get('source_dataset'),
        'source_format': row.get('source_format'),

        'issue_name': ERROR_CODES['annotation_errors']['neg_coords'],
        'event_type': 'fix',
        'level': 'annotation',
        'status': 'fixed',

        'new_x_min': x_min_new,
        'new_y_min': y_min_new,
        'new_x_max': x_max_new,
        'new_y_max': y_max_new,

        'field_name': 'bbox',
        'old_value': (row['x_min'], row['y_min'], row['x_max'], row['y_max']),
        'new_value': (x_min_new, y_min_new, x_max_new, y_max_new),

        'x_min': x_min_new,
        'y_min': y_min_new,
        'x_max': x_max_new,
        'y_max': y_max_new
    }

def row_to_unknown_class_warning_action(row):
    return {
        'annotation_id': row.get('annotation_id'),
        'image_name': row.get('image_name'),
        'source_dataset': row.get('source_dataset'),
        'source_format': row.get('source_format'),

        'issue_name': ERROR_CODES['annotation_errors']['unknown_class'],
        'event_type': 'warning',
        'level': 'annotation',
        'status': 'warning',

        'field_name': 'class_id',
        'old_value': row.get('class_id'),
        'new_value': row.get('class_id'),
        'expected_value': 'known class_id',
        'actual_value': row.get('class_id'),

        'class_id': row.get('class_id'),
        'x_min': row.get('x_min'),
        'y_min': row.get('y_min'),
        'x_max': row.get('x_max'),
        'y_max': row.get('y_max')
    }

def row_to_zero_area_bbox_remove_action(row):
    image_path = None
    if pd.notna(row.get('image_path')):
        image_path = Path(row['image_path'])

    return {
        'annotation_id': row.get('annotation_id'),
        'image_name': row.get('image_name'),
        'source_dataset': row.get('source_dataset'),
        'source_format': row.get('source_format'),

        'old_path': image_path,
        'new_path': None,
        'old_filename': image_path.name if image_path else row.get('image_filename'),
        'new_filename': None,

        'issue_name': ERROR_CODES['annotation_errors'].get(
            'zero_area_bbox', 'zero_area_bbox'
        ),
        'event_type': 'fix',
        'level': 'annotation',
        'status': 'dropped',

        'field_name': 'bbox',
        'old_value': (
            row.get('x_min'),
            row.get('y_min'),
            row.get('x_max'),
            row.get('y_max'),
        ),
        'new_value': None,
        'expected_value': 'bbox with positive width and height',
        'actual_value': 'bbox has zero width or height',

        'class_id': row.get('class_id'),
        'x_min': row.get('x_min'),
        'y_min': row.get('y_min'),
        'x_max': row.get('x_max'),
        'y_max': row.get('y_max')
    }



# -----
# WRAPPERS
#------

def apply_bbox_outside_fix(ann_df, data_quality_report_df=None):
    ann_df, data_quality_report_df, _ = apply_label_issue_engine(
        ann_df=ann_df,
        data_quality_report_df=data_quality_report_df,
        spec=BBOX_OUTSIDE_FIX_SPEC,
        error_col='validation_error',
        valid_col=None
    )
    return ann_df, data_quality_report_df

def apply_negative_coordinates_fix(ann_df, data_quality_report_df=None):
    ann_df, data_quality_report_df, _ = apply_label_issue_engine(
        ann_df=ann_df,
        data_quality_report_df=data_quality_report_df,
        spec=NEGATIVE_COORDS_FIX_SPEC,
        error_col='validation_error',
        valid_col=None
    )
    return ann_df, data_quality_report_df

def apply_unknown_class_warning(ann_df, data_quality_report_df=None):
    ann_df, data_quality_report_df, _ = apply_label_issue_engine(
        ann_df=ann_df,
        data_quality_report_df=data_quality_report_df,
        spec=UNKNOWN_CLASS_WARNING_SPEC,
        error_col='validation_error',
        valid_col=None
    )
    return ann_df, data_quality_report_df

def apply_zero_area_bbox_remove(
    ann_df,
    image_validation_df,
    zero_area_bbox_df,
    data_quality_report_df=None
):
    ann_df = ann_df.copy()
    image_validation_df = image_validation_df.copy()
    data_quality_report_df = data_quality_report_df.copy()
    
    ann_df, image_validation_df, data_quality_report_df, _ = fixer.apply_dataset_issue_engine(
        ann_df=ann_df,
        image_validation_df=image_validation_df,
        data_quality_report_df=data_quality_report_df,
        issue_df=zero_area_bbox_df,
        spec=ZERO_AREA_BBOX_REMOVE_SPEC
    )

    return ann_df, image_validation_df, data_quality_report_df

