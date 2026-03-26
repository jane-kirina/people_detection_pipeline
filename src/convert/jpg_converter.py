from pathlib import Path
import pandas as pd
from PIL import Image
import shutil

# Cutsom files
from config.image_manipulation import (normalize_extension)
from config.utils import (normalize_source_dataset, build_jpg_image_name)


# resolve real source image path
def find_source_image_path(source_folders, source_dataset, image_name, expected_format, formats_of_images):
    '''
    Try expected extension first, then other allowed formats
    '''
    source_dataset = normalize_source_dataset(source_dataset)
    expected_format = normalize_extension(expected_format)

    if source_dataset is None:
        return None

    if source_dataset not in source_folders:
        return None

    source_dir = Path(source_folders[source_dataset])

    if expected_format is not None:
        expected_path = source_dir / f'{image_name}{expected_format}'
        if expected_path.exists():
            return expected_path

    for ext in formats_of_images:
        ext = normalize_extension(ext)
        candidate = source_dir / f'{image_name}{ext}'
        if candidate.exists():
            return candidate

    return None

# save/copy one image to jpg
def save_image_as_jpg(src_path, dst_path):
    src_path = Path(src_path)
    dst_path = Path(dst_path)

    if normalize_extension(src_path.suffix) == '.jpg':
        shutil.copy2(src_path, dst_path)
        return

    with Image.open(src_path) as img:
        img.convert('RGB').save(dst_path, 'JPEG', quality=95)

def apply_convert_images_to_jpg(source_df, source_folders, output_path, formats_of_images):
    '''
    Convert all images to jpg and update dataframe metadata
    '''
    source_df = source_df.copy()

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    failed_rows = []

    unique_images_df = (
        source_df[['image_name', 'image_current_format', 'source_dataset']]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    for _, row in unique_images_df.iterrows():
        image_name = row['image_name']
        source_dataset = normalize_source_dataset(row['source_dataset'])
        expected_format = normalize_extension(row['image_current_format'])

        src_path = find_source_image_path(
            source_folders=source_folders,
            source_dataset=source_dataset,
            image_name=image_name,
            expected_format=expected_format,
            formats_of_images=formats_of_images
        )

        if src_path is None:
            failed_rows.append({
                'image_name': image_name,
                'source_dataset': source_dataset,
                'expected_format': expected_format,
                'source_path': source_folders.get(source_dataset),
                'error': 'missing file'
            })
            continue

        new_file_name = build_jpg_image_name(image_name, source_dataset)
        new_file_path = output_path / new_file_name

        try:
            save_image_as_jpg(src_path, new_file_path)
        except Exception as e:
            failed_rows.append({
                'image_name': image_name,
                'source_dataset': source_dataset,
                'expected_format': expected_format,
                'source_path': str(src_path),
                'error': str(e)
            })
            continue

        mask = (
            (source_df['image_name'] == image_name) &
            (source_df['source_dataset'].apply(normalize_source_dataset) == source_dataset)
        )

        source_df.loc[mask, 'image_current_format'] = '.jpg'

        if 'image_filename' in source_df.columns:
            source_df.loc[mask, 'image_filename'] = new_file_name

        if 'image_path' in source_df.columns:
            source_df.loc[mask, 'image_path'] = str(new_file_path)

    failed_image_convert_df = pd.DataFrame(failed_rows)

    print(f'Images converted/copied: {len(unique_images_df) - len(failed_rows)}')
    print(f'Failed files: {len(failed_rows)}')

    return source_df, failed_image_convert_df


'''
EXAMPLE:

updated_jpg_images_df, failed_image_convert_df = apply_convert_images_to_jpg(
    source_df=yolo_ready_ann_df,
    source_folders=SOURCE_DATASET_FOLDERS,
    output_path=IMAGE_CLEAN_PATH,
    formats_of_images=FORMATS_OF_IMAGES
)
'''