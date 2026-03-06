"""
Convert X-AnyLabeling annotations to YOLO detection format.

Usage:
    python yolo_convert.py \
        --root /path/to/HumanPoseAVADataset \
        --output /path/to/human_action_yolo/data \
        --labels use_mobilephone fire dangerous_object \
        --val-ratio 0.2 \
        --seed 42

X-AnyLabeling JSON format (per image):
    { "shapes": [{"label": "...", "points": [[x1,y1],[x2,y2],...]}],
      "imagePath": "frame_00000.jpg", "imageWidth": 1280, "imageHeight": 720 }

YOLO output structure:
    output/
      images/train/  images/val/
      labels/train/  labels/val/
      data.yaml
"""

import os
import json
import shutil
import argparse
import random
import yaml


ALL_LABELS = [
    'dangerous_object',
    'wrong_uniform'
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert X-AnyLabeling data to YOLO format')
    parser.add_argument(
        '--root', required=True,
        help='Root directory of X-AnyLabeling dataset')
    parser.add_argument(
        '--output', required=True,
        help='Output directory for YOLO dataset')
    parser.add_argument(
        '--labels', nargs='+', required=True,
        choices=ALL_LABELS,
        help=f'Labels to include. Choose from: {ALL_LABELS}')
    parser.add_argument(
        '--val-ratio', type=float, default=0.2,
        help='Validation split ratio (default: 0.2)')
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for train/val split (default: 42)')
    parser.add_argument(
        '--copy-images', action='store_true', default=False,
        help='Copy images instead of creating symlinks (default: symlink)')
    return parser.parse_args()


def collect_samples(root_dir, selected_labels):
    """Walk the dataset and collect (json_path, image_path) pairs
    that contain at least one selected label."""
    label_set = set(selected_labels)
    samples = []

    for dirpath, _, filenames in os.walk(root_dir):
        json_files = sorted(f for f in filenames if f.endswith('.json'))
        for jf in json_files:
            json_path = os.path.join(dirpath, jf)
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                print(f'[WARN] Skipping invalid JSON: {json_path}')
                continue

            # Check if any shape has a selected label
            has_selected = any(
                s.get('label') in label_set for s in data.get('shapes', []))
            if not has_selected:
                continue

            img_name = data.get('imagePath', '')
            img_path = os.path.join(dirpath, img_name)
            if not os.path.isfile(img_path):
                print(f'[WARN] Image not found: {img_path}')
                continue

            samples.append((json_path, img_path))

    return samples


def convert_annotation(json_path, label_to_id, img_w, img_h):
    """Parse one X-AnyLabeling JSON and return YOLO lines."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    lines = []
    for shape in data.get('shapes', []):
        label = shape.get('label')
        if label not in label_to_id:
            continue

        points = shape['points']
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]

        x_min = max(0.0, min(x_coords))
        y_min = max(0.0, min(y_coords))
        x_max = min(float(img_w), max(x_coords))
        y_max = min(float(img_h), max(y_coords))

        # YOLO format: class_id cx cy w h (all normalized to [0,1])
        cx = (x_min + x_max) / 2.0 / img_w
        cy = (y_min + y_max) / 2.0 / img_h
        w = (x_max - x_min) / img_w
        h = (y_max - y_min) / img_h

        if w <= 0 or h <= 0:
            continue

        class_id = label_to_id[label]
        lines.append(f'{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')

    return lines, data.get('imageWidth', img_w), data.get('imageHeight', img_h)


def write_data_yaml(output_dir, selected_labels):
    """Write YOLO data.yaml config file."""
    data = {
        'path': os.path.abspath(output_dir),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(selected_labels),
        'names': {i: name for i, name in enumerate(selected_labels)},
    }
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f'Saved {yaml_path}')


def main():
    args = parse_args()

    selected_labels = args.labels
    label_to_id = {label: idx for idx, label in enumerate(selected_labels)}

    print(f'Selected labels: {selected_labels}')
    print(f'Label mapping: {label_to_id}')

    # Collect all valid samples
    print(f'Scanning {args.root} ...')
    samples = collect_samples(args.root, selected_labels)
    print(f'Found {len(samples)} images with selected labels')

    if not samples:
        print('No data found. Check --root and --labels.')
        return

    # Train/val split
    random.seed(args.seed)
    random.shuffle(samples)
    val_count = int(len(samples) * args.val_ratio)
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]
    print(f'Train: {len(train_samples)}, Val: {len(val_samples)}')

    # Create output directories
    for split in ('train', 'val'):
        os.makedirs(os.path.join(args.output, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.output, 'labels', split), exist_ok=True)

    # Process samples
    stats = {'train': 0, 'val': 0}
    for split, split_samples in [('train', train_samples), ('val', val_samples)]:
        for json_path, img_path in split_samples:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            img_w = data['imageWidth']
            img_h = data['imageHeight']

            lines, _, _ = convert_annotation(json_path, label_to_id, img_w, img_h)
            if not lines:
                continue

            # Create a unique filename from relative path to avoid collisions
            rel = os.path.relpath(img_path, args.root)
            unique_name = rel.replace(os.sep, '_')
            base_name = os.path.splitext(unique_name)[0]
            ext = os.path.splitext(unique_name)[1]

            # Save image
            dst_img = os.path.join(args.output, 'images', split, base_name + ext)
            if args.copy_images:
                shutil.copy2(img_path, dst_img)
            else:
                # Use absolute symlink for cross-platform compatibility
                abs_src = os.path.abspath(img_path)
                if os.path.exists(dst_img):
                    os.remove(dst_img)
                try:
                    os.symlink(abs_src, dst_img)
                except OSError:
                    # Fallback to copy if symlinks not supported
                    shutil.copy2(img_path, dst_img)

            # Save label
            dst_label = os.path.join(args.output, 'labels', split, base_name + '.txt')
            with open(dst_label, 'w') as f:
                f.write('\n'.join(lines) + '\n')

            stats[split] += 1

    print(f'Written - Train: {stats["train"]}, Val: {stats["val"]}')

    # Write data.yaml
    write_data_yaml(args.output, selected_labels)

    print('Done!')


if __name__ == '__main__':
    main()
