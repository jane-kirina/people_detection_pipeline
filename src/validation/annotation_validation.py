# check if bboxes outside of image
def detect_bbox_size(df):
    df = df.copy()

    # bbox fits into actual image size
    df['fits_actual_size'] = (
        (df['x_max'] <= df['image_width']) &
        (df['y_max'] <= df['image_height'])
    )
    # bbox is (most likely) tied to original size
    df['fits_original_size'] = (
        (df['x_max'] <= df['image_width_original']) &
        (df['y_max'] <= df['image_height_original'])
    )

    return df


def rescaling_bboxes(df):
    df = df.copy()

    # saves original bbox coordinates for debbaging
    df['x_min_original'] = df['x_min']
    df['y_min_original'] = df['y_min']
    df['x_max_original'] = df['x_max']
    df['y_max_original'] = df['y_max']

    scale_x = df['image_width'] / df['image_width_original']
    scale_y = df['image_height'] / df['image_height_original']
    
    # save the scale
    df['scale_x'] = scale_x
    df['scale_y'] = scale_y

    # scaling factors
    scale_x = df['image_width'] / df['image_width_original']
    scale_y = df['image_height'] / df['image_height_original']

    # rescale bbox
    df['x_min'] = df['x_min'] * scale_x
    df['x_max'] = df['x_max'] * scale_x
    df['y_min'] = df['y_min'] * scale_y
    df['y_max'] = df['y_max'] * scale_y

    # recompute area
    df['old_area'] = df['area']
    df['area'] = (df['x_max'] - df['x_min']) * (df['y_max'] - df['y_min'])

    return df


def rescaling_n_clipping_bboxes(df):
    df = df.copy()

    df = rescaling_bboxes(df)

    # clip to image borders
    df['x_min'] = df['x_min'].clip(lower=0)
    df['y_min'] = df['y_min'].clip(lower=0)
    df['x_max'] = df[['x_max', 'image_width']].min(axis=1)
    df['y_max'] = df[['y_max', 'image_height']].min(axis=1)

    # recompute area
    # - fix swapped coordinates(ensure bbox coordinate order before computing area)
    df['x_min'], df['x_max'] = (
        df[['x_min', 'x_max']].min(axis=1),
        df[['x_min', 'x_max']].max(axis=1)
    )

    df['y_min'], df['y_max'] = (
        df[['y_min', 'y_max']].min(axis=1),
        df[['y_min', 'y_max']].max(axis=1)
    )

    df['old_area'] = df['area']
    df['area'] = (df['x_max'] - df['x_min']) * (df['y_max'] - df['y_min'])

    return df