from pathlib import Path

# Cutsom files
import parser
from config.constants import SOURCE_DEFAULTS

def extract_bbox_from_coco_annotation(ann):
    '''
    Extract bbox geometry from COCO annotation.

    COCO bbox format: [x_min, y_min, width, height]
    '''
    
    bbox = ann.get('bbox')

    # if bbox is incomplete -> return empty structure
    if not bbox or len(bbox) != 4:
        return parser.empty_geometry()

    x_min, y_min, width, height = bbox
    x_max = x_min + width
    y_max = y_min + height
    area = ann.get('area', width * height)

    return {
        'points': bbox,
        'x_min': x_min,
        'y_min': y_min,
        'x_max': x_max,
        'y_max': y_max,
        'area': area
    }

def extract_polygon_from_coco_annotation(ann):
    '''
    Extract geometry from COCO polygon segmentation
    Uses the first polygon only
    '''

    segmentation = ann.get('segmentation')

    if not segmentation:
        return parser.empty_geometry()

    polygon = segmentation[0]
    
    # polygon should contain at least 3 points -> 6 values
    if not polygon or len(polygon) < 6:
        return parser.empty_geometry()

    xs = polygon[0::2]
    ys = polygon[1::2]

    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)
    area = ann.get('area', (x_max - x_min) * (y_max - y_min))

    return {
        'points': polygon,
        'x_min': x_min,
        'y_min': y_min,
        'x_max': x_max,
        'y_max': y_max,
        'area': area
    }


def extract_json_raw_annotations(json_dataset):
    '''
    Convert JSON dataset into a list of raw annotation dicts
    No normalization here, only extracting data from XML
    '''

    # image_id -> image metadata
    images_map = {
        img['id']: {
            'image_name': Path(img['file_name']).stem,
            'image_format': Path(img['file_name']).suffix.lower(),
            'image_width': img['width'],
            'image_height': img['height']
        }
        for img in json_dataset['images']
    }

    # category_id -> label name
    categories_map = {
        cat['id']: cat['name']
        for cat in json_dataset['categories']
    }

    raw_annotations = []

    for annotation in json_dataset['annotations']:
        image_info = images_map[annotation['image_id']]

        # prefer bbox if it exists, otherwise try polygon
        if annotation.get('bbox') and len(annotation['bbox']) == 4:
            geometry = extract_bbox_from_coco_annotation(annotation)
        elif annotation.get('segmentation'):
            geometry = extract_polygon_from_coco_annotation(annotation)
        else:
            geometry = parser.empty_geometry()

        raw_annotations.append({
            'annotation_id': annotation['id'],

            # image data
            'image_name': image_info['image_name'],
            'image_format': image_info['image_format'],
            'image_width': image_info['image_width'],
            'image_height': image_info['image_height'],

            # annotation data
            'label_raw': categories_map.get(annotation['category_id']),
            'iscrowd': annotation.get('iscrowd', SOURCE_DEFAULTS['json']['iscrowd']),
            'occluded': SOURCE_DEFAULTS['json']['occluded'],
            
            # metadata
            'source_format': 'json',

            # geometry (unpacked)
            **geometry
        })

    return raw_annotations

def parse_json_annotations(json_dataset, image_dir, source_dataset, class_mapping):
    '''
    JSON -> DataFrame pipeline:
    1. Extract raw annotations from XML
    2. Normalize using common parser
    '''

    raw_annotations = extract_json_raw_annotations(json_dataset)
    return parser.parse_annotations(
        raw_annotations=raw_annotations,
        image_dir=image_dir,
        source_dataset=source_dataset,
        class_mapping=class_mapping
    )


'''
EXAMPLE OF USAGE

json_df = parse_json_annotations(
    json_dataset=label_json_1_dataset,
    image_dir=IMAGE_1_PATH,
    source_dataset='labels.json',
    class_mapping=CLASS_MAPPING
)

json_df.head()

'''