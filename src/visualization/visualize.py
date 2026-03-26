# Read one YOLO txt file
def read_yolo_file(label_path):
    rows = []

    with open(label_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            continue

        class_id, x_center, y_center, width, height = parts

        rows.append({
            'class_id': int(float(class_id)),
            'x_center': float(x_center),
            'y_center': float(y_center),
            'width': float(width),
            'height': float(height)
        })

    return rows

# Convert YOLO coordinates to bbox coordinates
def convert_yolo_to_bbox(yolo_row, image_width, image_height):
    x_center = yolo_row['x_center'] * image_width
    y_center = yolo_row['y_center'] * image_height
    bbox_width = yolo_row['width'] * image_width
    bbox_height = yolo_row['height'] * image_height

    x_min = x_center - bbox_width / 2
    y_min = y_center - bbox_height / 2
    x_max = x_center + bbox_width / 2
    y_max = y_center + bbox_height / 2

    return {
        'class_id': yolo_row['class_id'],
        'x_min': x_min,
        'y_min': y_min,
        'x_max': x_max,
        'y_max': y_max
    }

# Draw YOLO bounding boxes on one image
def draw_image_with_yolo_bbox(image_path, label_path):    
    image_path = Path(image_path)
    label_path = Path(label_path)

    image = cv2.imread(str(image_path))

    if image is None:
        print(f'Image not found: {image_path}')
        return

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image_height, image_width = image.shape[:2]

    yolo_rows = read_yolo_file(label_path)

    for yolo_row in yolo_rows:
        bbox_row = convert_yolo_to_bbox(
            yolo_row=yolo_row,
            image_width=image_width,
            image_height=image_height
        )

        x_min = int(bbox_row['x_min'])
        y_min = int(bbox_row['y_min'])
        x_max = int(bbox_row['x_max'])
        y_max = int(bbox_row['y_max'])

        cv2.rectangle(
            image,
            (int(x_min), int(y_min)),
            (int(x_max), int(y_max)),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            str(bbox_row['class_id']),
            (int(x_min), int(y_min) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1
        )

    plt.figure(figsize=(7, 7))
    plt.imshow(image)
    plt.title(image_path.name)
    plt.axis('off')
    plt.show()

def draw_random_images_with_yolo_bbox(images_path, labels_path, n_images=5):
    '''
    Draw random images with YOLO bounding boxes
    '''
    images_path = Path(images_path)
    labels_path = Path(labels_path)

    label_files = list(labels_path.glob('*.txt'))

    if len(label_files) == 0:
        print('No YOLO txt files found')
        return

    n_images = min(n_images, len(label_files)) # for random
    random_labels = random.sample(label_files, n_images)

    for label_path in random_labels:
        image_path = get_image_path_from_label(
            label_path=label_path,
            images_path=images_path
        )

        if image_path is None:
            print(f'Image not found for label: {label_path.name}')
            continue

        draw_image_with_yolo_bbox(
            image_path=image_path,
            label_path=label_path
        )
