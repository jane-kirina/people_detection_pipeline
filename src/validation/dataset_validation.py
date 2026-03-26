def find_annotations_without_image(ann_df, img_valid_df):
    ann_df = ann_df.copy()

    image_status = img_valid_df[
        ['image_name', 'image_current_format', 'image_exists', 'validation_error']
    ].drop_duplicates(subset=['image_name', 'image_current_format'])

    merged = ann_df.merge(
        image_status,
        on=['image_name', 'image_current_format'],
        how='left'
    )

    result = merged[
        (merged['image_exists'].isna()) | (merged['image_exists'] == False)
    ].copy()

    return result

def find_images_without_annotation(ann_df, img_valid_df):
    ann_images = ann_df[
        ['image_name', 'image_current_format']
    ].drop_duplicates()

    image_files = img_valid_df[
        ['image_name', 'image_current_format', 'image_exists']
    ].drop_duplicates()

    merged = image_files.merge(
        ann_images,
        on=['image_name', 'image_current_format'],
        how='left',
        indicator=True
    )

    result = merged[
        (merged['image_exists'] == True) &
        (merged['_merge'] == 'left_only')
    ].copy()

    return result

def find_duplicate_annotations(df):
    df = df.copy()

    key_cols = ['image_name','x_min','y_min','x_max','y_max','class_id']

    # to save origin data and source_dataset
    duplicate_mask = df.duplicated(subset=key_cols, keep=False)

    duplicates_df = df[duplicate_mask].copy()

    duplicates_df['duplicate_group'] = (
        duplicates_df
        .groupby(key_cols)
        .ngroup()
    )

    return duplicates_df