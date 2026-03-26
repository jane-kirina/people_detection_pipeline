from pathlib import Path
import pandas as pd

# Cutsom files
import fix.fixer as fixer
from config.specs_constants import (DEAD_PIXEL_WARNING_SPEC, INVALID_IMAGE_REMOVE_SPEC, FORMAT_MISMATCH_SPEC)
from config.constants import ERROR_CODES
from config.utils import ensure_list

# - - -
# ENGINE
# - - -
def apply_image_issue_engine(
    ann_df,
    image_validation_df,
    data_quality_report_df,
    spec,
    non_fatal_errors=None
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
    image_validation_df = image_validation_df.copy()

    fix_df = fixer.build_fix_df(image_validation_df, spec)

    if fix_df.empty:
        return ann_df, image_validation_df, data_quality_report_df, fix_df


    # SIDE NOTE: ideally, we want all ann_mode params in spec to be seperated from the functions(apply_image_issue_engine for example), 
    #            so making it easier to add new modes. For now, due to size of project, a simpler version with if-els will be implemented
    # - apply to ann_df
    if spec.get('ann_mode') == 'update':
        ann_df = fixer.apply_updates_by_action(
            df=ann_df,
            fix_df=fix_df,
            fields_map=spec.get('ann_fields_map', {})
        )
    elif spec.get('ann_mode') == 'drop':
        ann_df = fixer.drop_rows_by_action(
            df=ann_df,
            fix_df=fix_df
        )

    # - apply to image_validation_df
    if spec.get('image_validation_mode') == 'update':
        image_validation_df = fixer.apply_updates_by_action(
            df=image_validation_df,
            fix_df=fix_df,
            fields_map=spec.get('validation_fields_map', {})
        )

        remove_errors_after_apply = spec.get('remove_errors_after_apply', [])
        if remove_errors_after_apply:
            image_validation_df = fixer.cleanup_errors(
                df=image_validation_df,
                fix_df=fix_df,
                valid_col='image_is_valid',
                key_cols=('image_name', 'source_dataset'),
                error_codes_to_remove=remove_errors_after_apply,
                non_fatal_errors=non_fatal_errors
            )

    elif spec.get('image_validation_mode') == 'drop':
        image_validation_df = fixer.drop_rows_by_action(
            df=image_validation_df,
            fix_df=fix_df
        )

    # - append report
    data_quality_report_df = fixer.append_actions_to_report(
        data_quality_report_df=data_quality_report_df,
        fix_df=fix_df,
        spec=spec,
        report_id_prefix=spec.get('report_id_prefix', spec['name'])
    )

    return ann_df, image_validation_df, data_quality_report_df, fix_df

# - - - - - - - - - - - - 
# ROW TO ACTION
# - - - - - - - - - - - - 

def row_to_format_mismatch_action(row):
    old_path = Path(row['image_path_declared']) if pd.notna(row.get('image_path_declared')) else None
    new_path = Path(row['image_path_resolved']) if pd.notna(row.get('image_path_resolved')) else None

    old_filename = old_path.name if old_path else row.get('image_filename')
    new_filename = new_path.name if new_path else row.get('image_filename')

    old_format = row.get('image_original_format')
    new_format = new_path.suffix.lower() if new_path else row.get('image_current_format')

    return {
        'image_name': row.get('image_name'),
        'source_dataset': row.get('source_dataset'),
        'source_format': row.get('source_format'),

        'old_path': old_path,
        'new_path': new_path,
        'old_filename': old_filename,
        'new_filename': new_filename,

        'old_format': old_format,
        'new_format': new_format,

        'issue_name': ERROR_CODES['image_errors']['fmt_mismatch'],
        'event_type': 'fix',
        'level': 'image',
        'status': 'fixed',

        'field_name': 'image_format',
        'old_value': old_format,
        'new_value': new_format,
        'expected_value': old_format,
        'actual_value': new_format
    }

def row_to_invalid_image_remove_actions(row):
    errors = set(ensure_list(row.get('validation_error')))
    target_errors = [
        ERROR_CODES['image_errors']['corrupted'],
        ERROR_CODES['image_errors']['invalid'],
        ERROR_CODES['image_errors']['missing']
    ]

    old_path = None
    if pd.notna(row.get('image_path_resolved')):
        old_path = Path(row['image_path_resolved'])
    elif pd.notna(row.get('image_path_declared')):
        old_path = Path(row['image_path_declared'])

    old_filename = old_path.name if old_path else row.get('image_filename')

    actions = []
    for issue_name in target_errors:
        if issue_name not in errors:
            continue

        actions.append({
            'image_name': row.get('image_name'),
            'source_dataset': row.get('source_dataset'),
            'source_format': row.get('source_format'),

            'old_path': old_path,
            'new_path': None,
            'old_filename': old_filename,
            'new_filename': None,

            'issue_name': issue_name,
            'event_type': 'fix',
            'level': 'image',
            'status': 'dropped',

            'field_name': 'image_path',
            'old_value': str(old_path) if old_path else old_filename,
            'new_value': None,
            'expected_value': None,
            'actual_value': issue_name
        })

    return actions

def row_to_dead_pixel_warning_action(row):
    errors = set(ensure_list(row.get('validation_error')))
    warning_errors = [
        ERROR_CODES['image_errors']['dead_pxls_row'],
        ERROR_CODES['image_errors']['dead_pxls_col']
    ]

    matched = [err for err in warning_errors if err in errors]
    if not matched:
        return None

    image_path = None
    if pd.notna(row.get('image_path_resolved')):
        image_path = Path(row['image_path_resolved'])
    elif pd.notna(row.get('image_path_declared')):
        image_path = Path(row['image_path_declared'])

    return {
        'image_name': row.get('image_name'),
        'source_dataset': row.get('source_dataset'),
        'source_format': row.get('source_format'),

        'old_path': image_path,
        'new_path': None,
        'old_filename': row.get('image_filename'),
        'new_filename': None,

        'issue_name': 'possible_dead_pixels',
        'event_type': 'warning',
        'level': 'image',
        'status': 'warning',

        'field_name': 'image_pixels',
        'old_value': None,
        'new_value': None,
        'expected_value': 'no suspicious black row / column',
        'actual_value': ', '.join(matched)
    }

# ------
# Wrappers
# -------
def apply_image_format_fix(ann_df, image_validation_df, data_quality_report_df=None):
    ann_df, image_validation_df, data_quality_report_df, _ = apply_image_issue_engine(
        ann_df=ann_df,
        image_validation_df=image_validation_df,
        data_quality_report_df=data_quality_report_df,
        spec=FORMAT_MISMATCH_SPEC
    )
    return ann_df, image_validation_df, data_quality_report_df

def apply_invalid_image_remove(ann_df, image_validation_df, data_quality_report_df=None):
    ann_df, image_validation_df, data_quality_report_df, _ = apply_image_issue_engine(
        ann_df=ann_df,
        image_validation_df=image_validation_df,
        data_quality_report_df=data_quality_report_df,
        spec=INVALID_IMAGE_REMOVE_SPEC
    )
    return ann_df, image_validation_df, data_quality_report_df

def apply_dead_pixel_warning(ann_df, image_validation_df, data_quality_report_df=None):
    ann_df, image_validation_df, data_quality_report_df, _ = apply_image_issue_engine(
        ann_df=ann_df,
        image_validation_df=image_validation_df,
        data_quality_report_df=data_quality_report_df,
        spec=DEAD_PIXEL_WARNING_SPEC,
        non_fatal_errors={
            ERROR_CODES['image_errors']['dead_pxls_row'],
            ERROR_CODES['image_errors']['dead_pxls_col'],
        }
    )
    return ann_df, image_validation_df, data_quality_report_df









