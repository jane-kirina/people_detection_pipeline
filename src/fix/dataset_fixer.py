from pathlib import Path
import pandas as pd

# Cutsom files
import fix.fixer as fixer
from config.specs_constants import (IMAGE_WITHOUT_ANNOTATION_SPEC, ANN_WITHOUT_IMAGE_REMOVE_SPEC, ERROR_CODES)

def build_dataset_fix_df(issue_df, spec):
    '''
    Build one generic fix_df from already-filtered dataset issue DataFrame
    '''
    if issue_df is None or issue_df.empty:
        return pd.DataFrame()

    action_rows = []

    for _, row in issue_df.iterrows():
        actions = spec['row_to_actions'](row)

        if actions is None:
            continue

        if isinstance(actions, dict):
            actions = [actions]

        for action in actions:
            if action is None:
                continue

            action_rows.append({
                'action_name': spec['name'],
                'details': spec.get('details'),
                'recommended_action': spec.get('recommended_action'),
                **action
            })

    if not action_rows:
        return pd.DataFrame()

    return pd.DataFrame(action_rows).drop_duplicates().reset_index(drop=True)

def apply_dataset_issue_engine(
    ann_df,
    image_validation_df,
    data_quality_report_df,
    issue_df,
    spec
):
    ann_df = ann_df.copy()
    image_validation_df = image_validation_df.copy()

    fix_df = build_dataset_fix_df(issue_df, spec)

    if fix_df.empty:
        return ann_df, image_validation_df, data_quality_report_df, fix_df

    # - apply to ann_df
    if spec.get('ann_mode') == 'update':
        ann_df = fixer.apply_updates_by_action(
            df=ann_df,
            fix_df=fix_df,
            fields_map=spec.get('ann_fields_map', {}),
            key_cols=spec.get('ann_key_cols', ('annotation_id', 'source_dataset'))
        )
    elif spec.get('ann_mode') == 'drop':
        ann_df = fixer.drop_rows_by_action(
            df=ann_df,
            fix_df=fix_df,
            key_cols=spec.get('ann_key_cols', ('annotation_id', 'source_dataset'))
        )

    # - apply to image_validation_df
    if spec.get('image_validation_mode') == 'update':
        image_validation_df = fixer.apply_updates_by_action(
            df=image_validation_df,
            fix_df=fix_df,
            fields_map=spec.get('image_validation_fields_map', {}),
            key_cols=spec.get('image_validation_key_cols', ('image_name', 'source_dataset'))
        )
    elif spec.get('image_validation_mode') == 'drop':
        image_validation_df = fixer.drop_rows_by_action(
            df=image_validation_df,
            fix_df=fix_df,
            key_cols=spec.get('image_validation_key_cols', ('image_name', 'source_dataset'))
        )

    # - append to report
    data_quality_report_df = fixer.append_actions_to_report(
        data_quality_report_df=data_quality_report_df,
        fix_df=fix_df,
        spec=spec,
        report_id_prefix=spec.get('report_id_prefix', spec['name'])
    )

    return ann_df, image_validation_df, data_quality_report_df, fix_df

# - - -
# ROW TO ACTION
# - - - 

def row_to_ann_without_image_remove_action(row):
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

        'issue_name': ERROR_CODES['dataset_errors']['ann_without_img'],
        'event_type': 'fix',
        'level': 'annotation',
        'status': 'dropped',

        'field_name': 'image_name',
        'old_value': row.get('image_name'),
        'new_value': None,
        'expected_value': 'existing image',
        'actual_value': 'no matching image',

        'class_id': row.get('class_id'),
        'x_min': row.get('x_min'),
        'y_min': row.get('y_min'),
        'x_max': row.get('x_max'),
        'y_max': row.get('y_max')
    }

def row_to_image_without_annotation_action(row):
    image_path = None
    if pd.notna(row.get('image_path_resolved')):
        image_path = Path(row['image_path_resolved'])
    elif pd.notna(row.get('image_path_declared')):
        image_path = Path(row['image_path_declared'])
    elif pd.notna(row.get('image_path')):
        image_path = Path(row['image_path'])

    return {
        'image_name': row.get('image_name'),
        'source_dataset': row.get('source_dataset'),
        'source_format': row.get('source_format'),

        'old_path': image_path,
        'new_path': image_path,
        'old_filename': image_path.name if image_path else row.get('image_filename'),
        'new_filename': image_path.name if image_path else row.get('image_filename'),

        'issue_name': ERROR_CODES['dataset_errors']['img_without_ann'],
        'event_type': 'warning',
        'level': 'image',
        'status': 'kept',

        'field_name': 'has_annotation',
        'old_value': True,
        'new_value': False,
        'expected_value': True,
        'actual_value': False,

        'has_annotation_new': False
    }


#   ---- 
# WRAPPERS
#   ----
# wrappers
def apply_annotations_without_image_remove(
    ann_df,
    image_validation_df,
    ann_without_image_df,
    data_quality_report_df=None
):
    ann_df, image_validation_df, data_quality_report_df, _ = apply_dataset_issue_engine(
        ann_df=ann_df,
        image_validation_df=image_validation_df,
        data_quality_report_df=data_quality_report_df,
        issue_df=ann_without_image_df,
        spec=ANN_WITHOUT_IMAGE_REMOVE_SPEC
    )
    return ann_df, image_validation_df, data_quality_report_df

def apply_images_without_annotation_mark(
    ann_df,
    image_validation_df,
    image_without_ann_df,
    data_quality_report_df=None
):
    image_validation_df = image_validation_df.copy()

    if 'has_annotation' not in image_validation_df.columns:
        image_validation_df['has_annotation'] = True

    ann_df, image_validation_df, data_quality_report_df, _ = apply_dataset_issue_engine(
        ann_df=ann_df,
        image_validation_df=image_validation_df,
        data_quality_report_df=data_quality_report_df,
        issue_df=image_without_ann_df,
        spec=IMAGE_WITHOUT_ANNOTATION_SPEC
    )
    return ann_df, image_validation_df, data_quality_report_df



