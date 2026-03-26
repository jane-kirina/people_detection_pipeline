from sklearn.model_selection import train_test_split

# Cutsom files
from config.utils import (normalize_source_dataset, build_jpg_image_name)


def get_safe_stratify(df, column='stratify_key'):
    '''
    Return stratify column only if it is valid. Otherwise return None
    '''
    counts = df[column].value_counts()

    if counts.empty or counts.min() < 2:
        return None

    return df[column]

def prepare_image_df(source_df):
    '''
    Prepare image-level dataframe for splitting
    '''
    df = source_df.copy()

    df['source_dataset'] = df['source_dataset'].apply(normalize_source_dataset)

    df['image_key'] = [
        build_jpg_image_name(img, ds)
        for img, ds in zip(df['image_name'], df['source_dataset'])
    ]

    image_df = (
        df
        .groupby('image_key', as_index=False) # group by one img
        .agg(
            image_name=('image_name', 'first'), #get a first value
            source_dataset=('source_dataset', 'first'),
            stratify_key=( # create key from class_id: [2, 1, 2] -> '1_2'
                'class_id',
                lambda x: '_'.join(
                    str(int(c)) for c in sorted(set(x.dropna()))
                )
            )
        )
    )

    return df, image_df


def split_image_df(image_df, val_size=0.2, test_size=0.1, random_state=42):
    '''
    Split images into train / val / test
    '''
    temp_size = val_size + test_size

    train_df, temp_df = train_test_split(
        image_df,
        test_size=temp_size,
        random_state=random_state,
        shuffle=True,
        stratify=get_safe_stratify(image_df)
    )
 
    val_ratio = val_size / temp_size

    val_df, test_df = train_test_split(
        temp_df,
        test_size=1 - val_ratio,
        random_state=random_state,
        shuffle=True,
        stratify=get_safe_stratify(temp_df)
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )

def stratified_split_by_images(source_df, val_size=0.2, test_size=0.1, random_state=42):
    '''
    Full pipeline:
    1. Prepare image-level data
    2. Split
    3. Map splits back
    '''
    df, image_df = prepare_image_df(source_df)

    train_df, val_df, test_df = split_image_df(
        image_df,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state
    )

    # dict unpacking - a dictionary that maps each image to its split (train/val/test)
    split_map = { 
        **{k: 'train' for k in train_df['image_key']},
        **{k: 'val' for k in val_df['image_key']},
        **{k: 'test' for k in test_df['image_key']},
    }

    # - afte unpacking using .map() to assign the split back to the original dataframe
    df['split'] = df['image_key'].map(split_map)

    return (
        df.drop(columns=['image_key']),
        train_df,
        val_df,
        test_df
    )


'''
split_df, train_images_df, val_images_df, test_images_df = stratified_split_by_images(source_df=clean_ann_df)
'''