
from pathlib import Path
import pandas as pd

# Cutsom files
from config.utils import (build_jpg_image_name)
from config.constants import IMAGES_JPG_PATH

def build_split_image_df(source_df, split_name='test'):
    '''
    Build image-level dataframe for one split
    '''
    source_df = source_df.copy()
    source_df = source_df[source_df['split'] == split_name].copy()

    image_df = (
        source_df[['image_name', 'source_dataset']]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    image_df['image_file_name'] = [
        build_jpg_image_name(image_name, source_dataset)
        for image_name, source_dataset in zip(
            image_df['image_name'],
            image_df['source_dataset']
        )
    ]
    image_df['image_path'] = image_df['image_file_name'].apply(
        lambda image_file_name: IMAGES_JPG_PATH / image_file_name
    )

    return image_df

def build_gt_bbox_df(source_df, split_name='test'):
    '''
    Build ground-truth bbox dataframe for one split
    '''
    gt_df = source_df[source_df['split'] == split_name].copy()

    gt_df['image_file_name'] = [
        build_jpg_image_name(image_name, source_dataset)
        for image_name, source_dataset in zip(
            gt_df['image_name'],
            gt_df['source_dataset']
        )
    ]

    return gt_df[
        [
            'annotation_id',
            'image_name',
            'source_dataset',
            'image_file_name',
            'class_id',
            'x_min',
            'y_min',
            'x_max',
            'y_max'
        ]
    ].reset_index(drop=True)