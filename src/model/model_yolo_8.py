from ultralytics import YOLO
from pathlib import Path
import pandas as pd

# Cutsom files
from config.constants import (MODEL_CLASS_TO_TARGET_CLASS)

def run_yolo_inference(model, image_df, conf=0.25, imgsz=640):
    '''
    Run YOLO inference and return predicted boxes as dataframe
    '''
    image_paths = image_df['image_path'].tolist()

    results = model.predict(
        source=image_paths,
        conf=conf,
        imgsz=imgsz,
        verbose=False
    )

    pred_rows = []

    for result in results:
        image_file_name = Path(result.path).name

        for box in result.boxes:
            model_class_id = int(box.cls[0].item())
            model_class_name = model.names[model_class_id]

            if model_class_name not in MODEL_CLASS_TO_TARGET_CLASS:
                continue

            x_min, y_min, x_max, y_max = box.xyxy[0].tolist()

            pred_rows.append({
                'image_file_name': image_file_name,
                'class_id': MODEL_CLASS_TO_TARGET_CLASS[model_class_name],
                'model_class_name': model_class_name,
                'confidence': float(box.conf[0].item()),
                'x_min': float(x_min),
                'y_min': float(y_min),
                'x_max': float(x_max),
                'y_max': float(y_max),
            })

    return pd.DataFrame(pred_rows)

# ----
# IoU
# ----

def compute_iou(box1, box2):
    '''
    box format: [x1, y1, x2, y2]
    '''
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)

    box1_area = (box1[2]-box1[0]) * (box1[3]-box1[1])
    box2_area = (box2[2]-box2[0]) * (box2[3]-box2[1])

    union = box1_area + box2_area - inter_area

    return inter_area / union if union > 0 else 0


def match_predictions_to_gt(gt_image_df, pred_image_df):
    '''
    Greedy match predictions to GT by class_id and best IoU
    '''
    matched_rows = []
    used_pred_idx = set()

    for gt_idx, gt_row in gt_image_df.iterrows():
        same_class_pred_df = pred_image_df[pred_image_df['class_id'] == gt_row['class_id']]

        best_pred_idx = None
        best_iou = 0.0

        gt_box = [
            gt_row['x_min'],
            gt_row['y_min'],
            gt_row['x_max'],
            gt_row['y_max']
        ]

        for pred_idx, pred_row in same_class_pred_df.iterrows():
            if pred_idx in used_pred_idx:
                continue

            pred_box = [
                pred_row['x_min'],
                pred_row['y_min'],
                pred_row['x_max'],
                pred_row['y_max']
            ]

            iou = compute_iou(gt_box, pred_box)

            if iou > best_iou:
                best_iou = iou
                best_pred_idx = pred_idx

        matched_row = {
            'annotation_id': gt_row['annotation_id'],
            'image_file_name': gt_row['image_file_name'],
            'gt_class_id': gt_row['class_id'],
            'iou': best_iou,
            'matched': best_pred_idx is not None,
        }

        if best_pred_idx is not None:
            used_pred_idx.add(best_pred_idx)
            matched_row['pred_class_name'] = pred_image_df.loc[best_pred_idx, 'model_class_name']
            matched_row['confidence'] = pred_image_df.loc[best_pred_idx, 'confidence']
        else:
            matched_row['pred_class_name'] = None
            matched_row['confidence'] = None

        matched_rows.append(matched_row)

    matched_df = pd.DataFrame(matched_rows)
    false_positive_count = len(pred_image_df) - len(used_pred_idx)

    return matched_df, false_positive_count

def evaluate_iou_by_image(gt_df, pred_df):
    '''
    Calculate image-level IoU quality summary
    '''
    image_rows = []
    match_rows = []

    for image_file_name, gt_image_df in gt_df.groupby('image_file_name', sort=False):
        pred_image_df = pred_df[pred_df['image_file_name'] == image_file_name].copy()

        matched_df, false_positive_count = match_predictions_to_gt(
            gt_image_df=gt_image_df,
            pred_image_df=pred_image_df
        )

        if not matched_df.empty:
            match_rows.append(matched_df)

        image_rows.append({
            'image_file_name': image_file_name,
            'n_gt_boxes': len(gt_image_df),
            'n_pred_boxes': len(pred_image_df),
            'n_matched_boxes': int(matched_df['matched'].sum()) if not matched_df.empty else 0,
            'n_false_negative': int((~matched_df['matched']).sum()) if not matched_df.empty else len(gt_image_df),
            'n_false_positive': false_positive_count,
            'mean_iou': matched_df['iou'].mean() if not matched_df.empty else 0.0,
            'min_iou': matched_df['iou'].min() if not matched_df.empty else 0.0,
        })

    image_eval_df = pd.DataFrame(image_rows)
    match_eval_df = (
        pd.concat(match_rows, ignore_index=True)
        if match_rows else
        pd.DataFrame()
    )

    return image_eval_df, match_eval_df


'''
EXAMPLE

test_image_df = build_split_image_df(split_df, split_name=TARGET_SPLIT)
gt_test_df = build_gt_bbox_df(split_df, split_name=TARGET_SPLIT)

model = YOLO(MODEL_NAME)
pred_test_df = run_yolo_inference(model=model, image_df=test_image_df)

image_eval_df, match_eval_df = evaluate_iou_by_image(
    gt_df=gt_test_df,
    pred_df=pred_test_df
)

print(f'Split: {TARGET_SPLIT}')
print(f'Images: {len(test_image_df)}')
print(f'GT boxes: {len(gt_test_df)}')
print(f'Predicted boxes kept after class mapping: {len(pred_test_df)}')

image_eval_df.sort_values('mean_iou').head(10)

'''