from pathlib import Path
import pandas as pd

# Cutsom files
from config.utils import normalize_source_dataset

def build_yolo_line(row):
    '''
    Create one YOLO txt line from dataframe row
    '''
    return (
        f"{int(row['class_id'])} "
        f"{row['x_center']:.6f} "
        f"{row['y_center']:.6f} "
        f"{row['width']:.6f} "
        f"{row['height']:.6f}"
    )

def build_yolo_file_name(image_name, source_dataset):
    source_dataset = normalize_source_dataset(source_dataset)
    return f'{source_dataset}__{image_name}.txt'

def convert_bbox_to_yolo(row):
    x_min=row['x_min']
    y_min=row['y_min']
    x_max=row['x_max']
    y_max=row['y_max']
    
    image_width=row['image_width']
    image_height=row['image_height']

    values = [x_min, y_min, x_max, y_max, image_width, image_height]

    if any(pd.isna(v) for v in values):
        raise ValueError('missing bbox or image size')

    if image_width <= 0 or image_height <= 0:
        raise ValueError('invalid image size')

    bbox_width = x_max - x_min
    bbox_height = y_max - y_min

    if bbox_width <= 0 or bbox_height <= 0:
        raise ValueError('invalid bbox size')

    x_center = (x_min + x_max) / 2 / image_width
    y_center = (y_min + y_max) / 2 / image_height
    width = bbox_width / image_width
    height = bbox_height / image_height

    return x_center, y_center, width, height

def row_to_yolo_record(row):
    # if pd.isna(class_id):
    #     raise ValueError('missing class_id')

    # # TODO for now, we ignore unknown classes
    # if class_id == -1:
    #     raise ValueError('unknown class_id') # TODO for now it;s

    x_center, y_center, width, height = convert_bbox_to_yolo(row)

    return {
        'annotation_id': row['annotation_id'],
        'image_name': row['image_name'],
        'source_dataset': row['source_dataset'],
        'class_id': int(row['class_id']),
        'x_center': x_center,
        'y_center': y_center,
        'width': width,
        'height': height,
        'yolo_file_name': build_yolo_file_name(
            image_name = row['image_name'],
            source_dataset = row['source_dataset']
        )
    }

def build_yolo_annotation_df(source_df):
    '''
    Convert annotation dataframe to YOLO-ready dataframe
    '''
    source_df = source_df.copy()

    yolo_rows = []
    failed_rows = []

    for row in source_df.to_dict('records'):
        try:
            yolo_rows.append(row_to_yolo_record(row))
        except Exception as e:
            failed_rows.append({
                'annotation_id': row.get('annotation_id', None),
                'image_name': row.get('image_name', None),
                'source_dataset': row.get('source_dataset', None),
                'error': str(e),
            })

    yolo_df = pd.DataFrame(yolo_rows)
    failed_yolo_convert_df = pd.DataFrame(failed_rows)

    return yolo_df, failed_yolo_convert_df

def save_yolo_file(image_df, labels_path):
    image_df = image_df.copy()

    yolo_file_name = image_df['yolo_file_name'].iloc[0]
    yolo_file_path = Path(labels_path) / yolo_file_name

    lines = [
        build_yolo_line(row)
        for row in image_df.to_dict('records')
    ]

    yolo_file_path.write_text('\n'.join(lines), encoding='utf-8')

    return yolo_file_path

def save_yolo_files(yolo_df, labels_path):
    yolo_df = yolo_df.copy()

    labels_path = Path(labels_path)
    labels_path.mkdir(parents=True, exist_ok=True)

    saved_files = []

    grouped = (
        yolo_df
        .sort_values(['yolo_file_name', 'annotation_id'])
        .groupby('yolo_file_name', sort=False)
    )

    for _, image_df in grouped:
        yolo_file_path = save_yolo_file(
            image_df=image_df,
            labels_path=labels_path,
        )
        saved_files.append(str(yolo_file_path))

    return saved_files

def apply_convert_annotations_to_yolo(source_df, labels_path):
    '''
    Convert annotation dataframe to YOLO txt files
    '''
    yolo_df, failed_yolo_convert_df = build_yolo_annotation_df(source_df)

    if not yolo_df.empty:
        save_yolo_files(
            yolo_df=yolo_df,
            labels_path=labels_path,
        )

    print(f'YOLO files created: {yolo_df['yolo_file_name'].nunique() if not yolo_df.empty else 0}')
    print(f'Failed rows: {len(failed_yolo_convert_df)}')

    return yolo_df, failed_yolo_convert_df