from pathlib import Path

# Cutsom files
import parser
from config.constants import SOURCE_DEFAULTS

def extract_bbox_from_xml_annotation(box_tag):
    '''
    Extract bbox from XML <box> tag
    Returns empty geometry if any coordinate is missing
    '''

    xtl = box_tag.get('xtl')
    ytl = box_tag.get('ytl')
    xbr = box_tag.get('xbr')
    ybr = box_tag.get('ybr')

    # if bbox is incomplete -> return empty structure
    if any(v is None for v in [xtl, ytl, xbr, ybr]):
        return parser.empty_geometry()

    x_min = float(xtl)
    y_min = float(ytl)
    x_max = float(xbr)
    y_max = float(ybr)

    return {
        'points': [x_min, y_min, x_max, y_max],
        'x_min': x_min,
        'y_min': y_min,
        'x_max': x_max,
        'y_max': y_max,
        'area': (x_max - x_min) * (y_max - y_min)
    }


def extract_xml_raw_annotations(xml_dataset):
    '''
    Convert XML dataset into a list of raw annotation dicts
    No normalization here, only extracting data from XML
    '''
    raw_annotations = []
    annotation_id = 0

    for image_tag in xml_dataset.findall('image'):
        # basic image metadata
        image_name = Path(image_tag.get('name')).stem
        image_format = Path(image_tag.get('name')).suffix.lower()
        image_width = int(image_tag.get('width'))
        image_height = int(image_tag.get('height'))

        for box_tag in image_tag.findall('box'):
            geometry = extract_bbox_from_xml_annotation(box_tag)

            # default values (can be overridden by attributes)
            iscrowd = SOURCE_DEFAULTS['xml']['iscrowd']

            # try to read iscrowd from attributes
            for attr_tag in box_tag.findall('attribute'):
                if attr_tag.get('name') == 'iscrowd' and attr_tag.text not in (None, ''):
                    iscrowd = int(attr_tag.text)
                    break

            raw_annotations.append({
                'annotation_id': annotation_id,

                # image data
                'image_name': image_name,
                'image_format': image_format,
                'image_width': image_width,
                'image_height': image_height,

                # annotation data
                'label_raw': box_tag.get('label'),
                'iscrowd': iscrowd,
                'occluded': int(box_tag.get('occluded', SOURCE_DEFAULTS['xml']['occluded'])),

                # metadata
                'source_format': 'xml',

                # geometry (unpacked)
                **geometry
            })

            annotation_id += 1

    return raw_annotations


def parse_xml_annotations(xml_dataset, image_dir, source_dataset, class_mapping):
    '''
    XML -> DataFrame pipeline:
    1. Extract raw annotations from XML
    2. Normalize using common parser
    '''

    raw_annotations = extract_xml_raw_annotations(xml_dataset)
    return parser.parse_annotations(
        raw_annotations=raw_annotations,
        image_dir=image_dir,
        source_dataset=source_dataset,
        class_mapping=class_mapping
    )


'''
EXAMPLE OF USAGE

xml_df = parse_xml_annotations(
    xml_dataset=label_xml_2_dataset_root,
    image_dir=IMAGE_2_PATH,
    source_dataset='labels.xml',
    class_mapping=CLASS_MAPPING
)

xml_df.head()

'''