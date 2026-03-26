import pandas as pd
import cv2
import matplotlib.pyplot as plt

# Cutsom files
from config.utils import build_jpg_image_name
from config.constants import IMAGES_JPG_PATH


def build_error_flag_df(report_df):
    '''
    Build image-level error summary from data quality report
    '''
    report_df = report_df.copy()

    required_cols = {'image_name', 'source_dataset', 'issue_name', 'status'}
    if not required_cols.issubset(report_df.columns):
        return pd.DataFrame(columns=['image_file_name', 'report_issue_count', 'report_issues'])

    report_df = report_df[
        report_df['image_name'].notna() &
        report_df['source_dataset'].notna()
    ].copy()

    report_df['image_file_name'] = [
        build_jpg_image_name(image_name, source_dataset)
        for image_name, source_dataset in zip(
            report_df['image_name'],
            report_df['source_dataset']
        )
    ]

    error_flag_df = (
        report_df
        .groupby('image_file_name', as_index=False)
        .agg(
            report_issue_count=('issue_name', 'nunique'),
            report_issues=('issue_name', lambda x: ', '.join(sorted(set(map(str, x)))))
        )
    )

    return error_flag_df


def draw_image_with_gt_and_pred(image_path, gt_image_df, pred_image_df):
    '''
    Draw GT and predicted boxes on image
    '''
    image = cv2.imread(str(image_path))

    if image is None:
        print(f'Image not found: {image_path}')
        return

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for _, gt_row in gt_image_df.iterrows():
        x_min = int(gt_row['x_min'])
        y_min = int(gt_row['y_min'])
        x_max = int(gt_row['x_max'])
        y_max = int(gt_row['y_max'])

        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"GT {int(gt_row['class_id'])}",
            (x_min, max(15, y_min - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    for _, pred_row in pred_image_df.iterrows():
        x_min = int(pred_row['x_min'])
        y_min = int(pred_row['y_min'])
        x_max = int(pred_row['x_max'])
        y_max = int(pred_row['y_max'])

        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
        cv2.putText(
            image,
            f"Pred {int(pred_row['class_id'])} {pred_row['confidence']:.2f}",
            (x_min, min(image.shape[0] - 5, y_max + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1
        )

    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    plt.title(image_path.name)
    plt.axis('off')
    plt.show()


def get_worst_pred(image_eval_df, data_quality_report_df):
    worst_images_df = (
        image_eval_df
        .sort_values(
            ['mean_iou', 'n_false_negative', 'n_false_positive', 'min_iou'],
            ascending=[True, False, False, True]
        )
        .head(10)
        .reset_index(drop=True)
    )
    if 'updated_data_quality_report_df' in globals():
        error_flag_df = build_error_flag_df(data_quality_report_df)
        worst_images_df = worst_images_df.merge(
            error_flag_df,
            on='image_file_name',
            how='left'
        )

    return worst_images_df

def draw_worst_pred(worst_images_df, gt_test_df, pred_test_df):
    for image_file_name in worst_images_df['image_file_name']:
        image_path = IMAGES_JPG_PATH / image_file_name

        gt_image_df = gt_test_df[gt_test_df['image_file_name'] == image_file_name]
        pred_image_df = pred_test_df[pred_test_df['image_file_name'] == image_file_name]

        draw_image_with_gt_and_pred(
            image_path=image_path,
            gt_image_df=gt_image_df,
            pred_image_df=pred_image_df
        )

    