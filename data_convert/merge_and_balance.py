"""
Merge X-AnyLabeling data (wrong_uniform + dangerous_object) with
combined_gunsnknifes YOLO data (pistol + knife -> dangerous_object),
and balance the two classes.

Final classes:
    0: wrong_uniform
    1: dangerous_object

Usage:
    python data_convert/merge_and_balance.py \
        --xanylabel-root /mnt/c/Users/tults/Downloads/HumanPoseAVADataset \
        --gunknife-root /mnt/c/Users/tults/Downloads/HumanPoseAVADataset/combined_gunsnknifes \
        --output /mnt/c/Users/tults/Project/human_action_yolo/data \
        --val-ratio 0.2 \
        --seed 42
"""

import os
import json
import shutil
import argparse
import random
import yaml
from collections import defaultdict

# Final label mapping
FINAL_LABELS = ['wrong_uniform', 'dangerous_object']
FINAL_LABEL_TO_ID = {name: i for i, name in enumerate(FINAL_LABELS)}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Merge and balance wrong_uniform + dangerous_object data')
    parser.add_argument(
        '--xanylabel-root', required=True,
        help='Root of X-AnyLabeling dataset')
    parser.add_argument(
        '--gunknife-root', required=True,
        help='Root of combined_gunsnknifes YOLO dataset')
    parser.add_argument(
        '--output', required=True,
        help='Output directory for merged YOLO dataset')
    parser.add_argument(
        '--val-ratio', type=float, default=0.2,
        help='Validation split ratio (default: 0.2)')
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)')
    return parser.parse_args()


def collect_xanylabel_samples(root_dir):
    """Collect X-AnyLabeling samples grouped by label."""
    samples = defaultdict(list)  # label -> [(json_path, img_path)]

    for dirpath, _, filenames in os.walk(root_dir):
        # Skip the combined_gunsnknifes subdirectory
        if 'combined_gunsnknifes' in dirpath:
            continue
        json_files = sorted(f for f in filenames if f.endswith('.json'))
        for jf in json_files:
            json_path = os.path.join(dirpath, jf)
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

            img_name = data.get('imagePath', '')
            img_path = os.path.join(dirpath, img_name)
            if not os.path.isfile(img_path):
                continue

            labels_in_file = set()
            for shape in data.get('shapes', []):
                label = shape.get('label')
                if label in ('wrong_uniform', 'dangerous_object'):
                    labels_in_file.add(label)

            for label in labels_in_file:
                samples[label].append((json_path, img_path))

    return samples


def convert_xanylabel_to_yolo(json_path, keep_labels):
    """Convert one X-AnyLabeling JSON to YOLO lines, keeping only specified labels."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    img_w = data['imageWidth']
    img_h = data['imageHeight']
    lines = []

    for shape in data.get('shapes', []):
        label = shape.get('label')
        if label not in keep_labels:
            continue

        class_id = FINAL_LABEL_TO_ID[label]
        points = shape['points']
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]

        x_min = max(0.0, min(x_coords))
        y_min = max(0.0, min(y_coords))
        x_max = min(float(img_w), max(x_coords))
        y_max = min(float(img_h), max(y_coords))

        cx = (x_min + x_max) / 2.0 / img_w
        cy = (y_min + y_max) / 2.0 / img_h
        w = (x_max - x_min) / img_w
        h = (y_max - y_min) / img_h

        if w <= 0 or h <= 0:
            continue

        lines.append(f'{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')

    return lines


def collect_gunknife_samples(gunknife_root):
    """Collect (img_path, label_path) from combined_gunsnknifes YOLO dataset."""
    samples = []
    for split in ('train', 'val', 'test'):
        img_dir = os.path.join(gunknife_root, split, 'images')
        lbl_dir = os.path.join(gunknife_root, split, 'labels')
        if not os.path.isdir(img_dir):
            continue
        for fname in os.listdir(img_dir):
            base, ext = os.path.splitext(fname)
            if ext.lower() not in ('.jpg', '.jpeg', '.png', '.bmp'):
                continue
            img_path = os.path.join(img_dir, fname)
            lbl_path = os.path.join(lbl_dir, base + '.txt')
            if os.path.isfile(lbl_path):
                samples.append((img_path, lbl_path))
    return samples


def remap_gunknife_labels(lbl_path):
    """Read a guns/knifes label file and remap all classes to dangerous_object (1)."""
    lines = []
    with open(lbl_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                # Remap pistol(0) and knife(1) -> dangerous_object(1)
                parts[0] = str(FINAL_LABEL_TO_ID['dangerous_object'])
                lines.append(' '.join(parts))
    return lines


def write_sample(img_src, yolo_lines, dst_img_path, dst_lbl_path):
    """Copy image and write label file."""
    shutil.copy2(img_src, dst_img_path)
    with open(dst_lbl_path, 'w') as f:
        f.write('\n'.join(yolo_lines) + '\n')


def main():
    args = parse_args()
    random.seed(args.seed)

    # --- Step 1: Collect X-AnyLabeling data ---
    print('Scanning X-AnyLabeling data...')
    xa_samples = collect_xanylabel_samples(args.xanylabel_root)
    xa_wrong = xa_samples.get('wrong_uniform', [])
    xa_danger = xa_samples.get('dangerous_object', [])
    print(f'  X-AnyLabeling wrong_uniform:    {len(xa_wrong)}')
    print(f'  X-AnyLabeling dangerous_object: {len(xa_danger)}')

    # --- Step 2: Collect guns/knifes data ---
    print('Scanning guns/knifes data...')
    gk_samples = collect_gunknife_samples(args.gunknife_root)
    print(f'  Guns/knifes total: {len(gk_samples)}')

    # --- Step 3: Balance ---
    # Target: match wrong_uniform count
    target_danger = len(xa_wrong)
    need_from_gk = max(0, target_danger - len(xa_danger))

    random.shuffle(gk_samples)
    if need_from_gk < len(gk_samples):
        gk_selected = gk_samples[:need_from_gk]
    else:
        gk_selected = gk_samples
    total_danger = len(xa_danger) + len(gk_selected)

    print(f'\nBalancing:')
    print(f'  Target per class:   ~{target_danger}')
    print(f'  wrong_uniform:      {len(xa_wrong)}')
    print(f'  dangerous_object:   {total_danger} '
          f'({len(xa_danger)} xanylabel + {len(gk_selected)} guns/knifes)')

    # --- Step 4: Build unified sample list ---
    # Each entry: (source_type, source_data, unique_key)
    all_samples = []

    for json_path, img_path in xa_wrong:
        rel = os.path.relpath(img_path, args.xanylabel_root)
        key = 'xa_' + rel.replace(os.sep, '_')
        all_samples.append(('xanylabel', (json_path, img_path, {'wrong_uniform'}), key))

    for json_path, img_path in xa_danger:
        rel = os.path.relpath(img_path, args.xanylabel_root)
        key = 'xa_' + rel.replace(os.sep, '_')
        all_samples.append(('xanylabel', (json_path, img_path, {'dangerous_object'}), key))

    for img_path, lbl_path in gk_selected:
        key = 'gk_' + os.path.basename(img_path)
        all_samples.append(('gunknife', (img_path, lbl_path), key))

    # Shuffle and split
    random.shuffle(all_samples)
    val_count = int(len(all_samples) * args.val_ratio)
    val_set = all_samples[:val_count]
    train_set = all_samples[val_count:]

    print(f'\nSplit: Train={len(train_set)}, Val={len(val_set)}')

    # --- Step 5: Create output ---
    for split in ('train', 'val'):
        os.makedirs(os.path.join(args.output, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(args.output, 'labels', split), exist_ok=True)

    stats = {'train': 0, 'val': 0}
    for split, split_data in [('train', train_set), ('val', val_set)]:
        total = len(split_data)
        for i, (src_type, src_data, key) in enumerate(split_data):
            if (i + 1) % 500 == 0 or (i + 1) == total:
                print(f'  [{split}] {i + 1}/{total}', flush=True)

            base = os.path.splitext(key)[0]
            ext = os.path.splitext(key)[1] or '.jpg'
            dst_img = os.path.join(args.output, 'images', split, base + ext)
            dst_lbl = os.path.join(args.output, 'labels', split, base + '.txt')

            if src_type == 'xanylabel':
                json_path, img_path, keep_labels = src_data
                yolo_lines = convert_xanylabel_to_yolo(json_path, keep_labels)
                if not yolo_lines:
                    continue
                write_sample(img_path, yolo_lines, dst_img, dst_lbl)
            else:
                img_path, lbl_path = src_data
                yolo_lines = remap_gunknife_labels(lbl_path)
                if not yolo_lines:
                    continue
                write_sample(img_path, yolo_lines, dst_img, dst_lbl)

            stats[split] += 1

    print(f'\nWritten: Train={stats["train"]}, Val={stats["val"]}')

    # --- Step 6: Write data.yaml ---
    data_cfg = {
        'path': os.path.abspath(args.output),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(FINAL_LABELS),
        'names': {i: name for i, name in enumerate(FINAL_LABELS)},
    }
    yaml_path = os.path.join(args.output, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data_cfg, f, default_flow_style=False, sort_keys=False)
    print(f'Saved {yaml_path}')
    print('Done!')


if __name__ == '__main__':
    main()
