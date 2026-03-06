"""
Check label distribution of a YOLO dataset.

Usage:
    python data_convert/label_metric.py \
        --data /path/to/human_action_yolo/data \
        --split train val

Reads label .txt files from labels/train/ and labels/val/ directories,
and uses data.yaml to map class IDs to label names.
"""

import os
import argparse
import yaml
from collections import Counter


def load_data_yaml(data_dir):
    """Load data.yaml and return the class names dict {id: name}."""
    yaml_path = os.path.join(data_dir, 'data.yaml')
    if not os.path.isfile(yaml_path):
        return {}
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    names = data.get('names', {})
    # Ensure keys are int
    return {int(k): v for k, v in names.items()}


def count_labels(labels_dir):
    """Count bounding boxes per class_id in a YOLO labels directory.
    Returns (class_counter, total_boxes, total_images, empty_images)."""
    counter = Counter()
    total_boxes = 0
    total_images = 0
    empty_images = 0

    if not os.path.isdir(labels_dir):
        return counter, total_boxes, total_images, empty_images

    for fname in sorted(os.listdir(labels_dir)):
        if not fname.endswith('.txt'):
            continue
        total_images += 1
        fpath = os.path.join(labels_dir, fname)
        boxes_in_file = 0
        with open(fpath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    counter[class_id] += 1
                    boxes_in_file += 1
                    total_boxes += 1
        if boxes_in_file == 0:
            empty_images += 1

    return counter, total_boxes, total_images, empty_images


def print_distribution(split_name, labels_dir, class_names):
    """Print label distribution for one split."""
    counter, total_boxes, total_images, empty_images = count_labels(labels_dir)

    print(f'\n=== {split_name.upper()} SET ===')
    print(f'Total images:       {total_images}')
    print(f'Empty images:       {empty_images}')
    print(f'Total bounding boxes: {total_boxes}')

    if not counter:
        print('No labels found.')
        return counter

    print(f"\n{'Class ID':<10} | {'Label':<25} | {'Count':<10} | {'Ratio':<10}")
    print('-' * 60)

    for class_id in sorted(counter.keys()):
        count = counter[class_id]
        name = class_names.get(class_id, 'unknown')
        ratio = count / total_boxes if total_boxes > 0 else 0
        print(f'{class_id:<10} | {name:<25} | {count:<10} | {ratio:<10.2%}')

    return counter


def parse_args():
    parser = argparse.ArgumentParser(
        description='Check label distribution of YOLO dataset')
    parser.add_argument(
        '--data', required=True,
        help='Root of YOLO dataset (contains data.yaml, images/, labels/)')
    parser.add_argument(
        '--split', nargs='+', default=['train', 'val'],
        help='Splits to check (default: train val)')
    return parser.parse_args()


def main():
    args = parse_args()

    class_names = load_data_yaml(args.data)
    if class_names:
        print(f'Loaded class names: {class_names}')
    else:
        print('[WARN] data.yaml not found or has no names, using class IDs only.')

    all_counters = {}
    for split in args.split:
        labels_dir = os.path.join(args.data, 'labels', split)
        counter = print_distribution(split, labels_dir, class_names)
        all_counters[split] = counter

    # Combined summary if multiple splits
    if len(args.split) > 1:
        combined = Counter()
        for c in all_counters.values():
            combined.update(c)
        total = sum(combined.values())

        print(f'\n=== COMBINED ({" + ".join(args.split)}) ===')
        print(f'Total bounding boxes: {total}')
        print(f"\n{'Class ID':<10} | {'Label':<25} | {'Count':<10} | {'Ratio':<10}")
        print('-' * 60)
        for class_id in sorted(combined.keys()):
            count = combined[class_id]
            name = class_names.get(class_id, 'unknown')
            ratio = count / total if total > 0 else 0
            print(f'{class_id:<10} | {name:<25} | {count:<10} | {ratio:<10.2%}')

        # Imbalance warning
        if len(combined) >= 2:
            counts = list(combined.values())
            max_c, min_c = max(counts), min(counts)
            if min_c > 0 and max_c / min_c > 10:
                print(f'\n[WARN] Class imbalance detected: max/min ratio = {max_c / min_c:.1f}x')


if __name__ == '__main__':
    main()
