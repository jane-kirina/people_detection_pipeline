from pathlib import Path
import pandas as pd

# Cutsom files
from config.utils import (compute_image_is_valid, remove_error_codes, build_key_mask, ensure_list)


def next_report_id(data_quality_report_df, prefix): # TODO change to general id 
    if data_quality_report_df is None or data_quality_report_df.empty:
        return f'{prefix}_1'
    return f'{prefix}_{len(data_quality_report_df) + 1}'

def build_fix_df(source_df, spec, error_col='validation_error'):
    '''
    Build one generic fix_df from source_df, spec must contain:
        - name
        - target_errors
        - row_to_actions(row) -> dict, list[dict] or None
    '''
    if source_df is None or source_df.empty:
        return pd.DataFrame()

    action_rows = []
    target_errors = set(spec['target_errors'])

    for _, row in source_df.iterrows():
        row_errors = set(ensure_list(row.get(error_col)))

        if not row_errors.intersection(target_errors):
            continue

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

# -------------
# ACTIONS
# -------------

# generic table mutators
def apply_updates_by_action(df, fix_df, fields_map, key_cols=('image_name', 'source_dataset')):
    '''
    fields_map: {df_column: fix_df_column}
    '''
    if df is None or df.empty or fix_df is None or fix_df.empty:
        return df

    df = df.copy()

    for _, action_row in fix_df.iterrows():
        mask = build_key_mask(df, action_row, key_cols=key_cols)

        if not mask.any():
            continue

        for df_col, action_col in fields_map.items():
            if df_col not in df.columns:
                continue

            old_col = f'{df_col}_old'
            df.loc[mask, old_col] = df.loc[mask, df_col]

            new_value = action_row.get(action_col)
            if isinstance(new_value, Path):
                new_value = str(new_value)

            df.loc[mask, df_col] = new_value

    return df


def drop_rows_by_action(df, fix_df, key_cols=('image_name', 'source_dataset')):
    if df is None or df.empty or fix_df is None or fix_df.empty:
        return df

    df = df.copy()
    drop_mask = pd.Series(False, index=df.index)

    for _, action_row in fix_df.iterrows():
        drop_mask |= build_key_mask(df, action_row, key_cols=key_cols)

    return df.loc[~drop_mask].reset_index(drop=True)

# = = =
#CLEA UP ERROR
# = = =
def cleanup_errors(
    df,
    fix_df,
    error_codes_to_remove,
    error_col='validation_error',
    valid_col=None,
    key_cols=('source_dataset'),
    non_fatal_errors=None,
):
    if df is None or df.empty or fix_df is None or fix_df.empty:
        return df

    df = df.copy()

    for _, action_row in fix_df.iterrows():
        mask = build_key_mask(df, action_row, key_cols=key_cols)

        if not mask.any():
            continue

        df.loc[mask, error_col] = (
            df.loc[mask, error_col]
            .apply(lambda errs: remove_error_codes(errs, error_codes_to_remove))
        )

    if valid_col in df.columns:
        df[valid_col] = df[error_col].apply(
            lambda errs: compute_image_is_valid(errs, non_fatal_errors=non_fatal_errors)
        )

    return df

# - - - - 
# REPORT
# - - - - 
# report appender
def append_actions_to_report(data_quality_report_df, fix_df, spec=None, report_id_prefix='action'):
    if fix_df is None or fix_df.empty:
        return data_quality_report_df

    report_rows = []
    start_idx = 1 if data_quality_report_df is None or data_quality_report_df.empty else len(data_quality_report_df) + 1

    for i, (_, row) in enumerate(fix_df.iterrows(), start=start_idx):
        old_path = row.get('old_path')
        new_path = row.get('new_path')

        report_rows.append({
            'report_id': f'{report_id_prefix}_{i}',
            'event_type': row.get('event_type', 'fix'),
            'level': row.get('level', 'image'),
            'issue_name': row.get('issue_name'),

            'status': row.get('status'),

            'source_dataset': row.get('source_dataset'),
            'source_format': row.get('source_format'),

            'image_name': row.get('image_name'),
            'image_filename': row.get('new_filename', row.get('old_filename')),
            'image_path': str(new_path) if pd.notna(new_path) else (str(old_path) if pd.notna(old_path) else None),
            'annotation_id': row.get('annotation_id'),

            'field_name': row.get('field_name'),
            'old_value': row.get('old_value'),
            'new_value': row.get('new_value'),
            'expected_value': row.get('expected_value'),
            'actual_value': row.get('actual_value'),

            'class_id': row.get('class_id'),
            'x_min': row.get('x_min'),
            'y_min': row.get('y_min'),
            'x_max': row.get('x_max'),
            'y_max': row.get('y_max'),

            'details': row.get('details', spec.get('details') if spec else None),
            'recommended_action': row.get('recommended_action', spec.get('recommended_action') if spec else None)
        })

    report_fix_df = pd.DataFrame(report_rows)

    if data_quality_report_df is None or data_quality_report_df.empty:
        return report_fix_df

    return pd.concat([data_quality_report_df, report_fix_df], ignore_index=True)
