"""
Train YOLOv8 detection model on the converted dataset.

Saves logs and checkpoints to work_dirs/<timestamp>/ (like mmaction2).

Usage:
    python train.py --data data/data.yaml --model yolov8n.pt --epochs 100
    python train.py --data data/data.yaml --model yolov8s.pt --epochs 200 --imgsz 640 --batch 16

Requirements:
    pip install ultralytics
"""

import os
import json
import argparse
import logging
from datetime import datetime

from ultralytics import YOLO
from ultralytics import settings as ultra_settings


def setup_work_dir():
    """Create work_dirs/<timestamp> directory and return its path."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    work_dir = os.path.join('work_dirs', timestamp)
    os.makedirs(work_dir, exist_ok=True)
    return work_dir


def setup_logger(work_dir):
    """Setup file + console logger, saving to work_dir/train.log."""
    logger = logging.getLogger('train')
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    fh = logging.FileHandler(os.path.join(work_dir, 'train.log'))
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def save_config(work_dir, args):
    """Save training config to work_dir/config.json."""
    config = vars(args).copy()
    config['work_dir'] = work_dir
    config['start_time'] = datetime.now().isoformat()
    cfg_path = os.path.join(work_dir, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(config, f, indent=2)
    return cfg_path


def parse_args():
    parser = argparse.ArgumentParser(description='Train YOLOv8 detection model')
    parser.add_argument(
        '--data', type=str, default='data/data.yaml',
        help='Path to data.yaml (default: data/data.yaml)')
    parser.add_argument(
        '--model', type=str, default='yolo11m.pt',
        help='Pretrained model (default: yolo11m.pt). '
             'Options: yolo11n/s/m/l/x.pt, yolov8n/s/m/l/x.pt')
    parser.add_argument(
        '--epochs', type=int, default=200,
        help='Number of training epochs (default: 100)')
    parser.add_argument(
        '--imgsz', type=int, default=640,
        help='Input image size (default: 640)')
    parser.add_argument(
        '--batch', type=int, default=8,
        help='Batch size (default: 16)')
    parser.add_argument(
        '--device', type=str, default='0',
        help='Device to train on: 0, 1, cpu (default: 0)')
    parser.add_argument(
        '--workers', type=int, default=8,
        help='Number of dataloader workers (default: 8)')
    parser.add_argument(
        '--patience', type=int, default=30,
        help='Early stopping patience (default: 20)')
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Path to checkpoint to resume training from')
    return parser.parse_args()


def main():
    args = parse_args()

    work_dir = setup_work_dir()
    logger = setup_logger(work_dir)
    cfg_path = save_config(work_dir, args)

    logger.info(f'Work dir: {os.path.abspath(work_dir)}')
    logger.info(f'Config saved: {cfg_path}')
    logger.info(f'Args: {vars(args)}')

    if args.resume:
        model = YOLO(args.resume)
        logger.info(f'Resuming from {args.resume}')
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        logger.info(f'Training with model={args.model}, data={args.data}')
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=work_dir,
            name='train',
            patience=args.patience,
            # Optimizer
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            weight_decay=0.0005,
            warmup_epochs=5,
            # Augmentation
            mosaic=1.0,
            mixup=0.15,
            copy_paste=0.1,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=10.0,
            translate=0.2,
            scale=0.5,
            flipud=0.1,
            fliplr=0.5,
            close_mosaic=20,
            # Save
            save_period=10,
            val=True,
        )

    # Run validation on best model
    logger.info('Running validation on best model...')
    metrics = model.val()
    logger.info(f'mAP50:    {metrics.box.map50:.4f}')
    logger.info(f'mAP50-95: {metrics.box.map:.4f}')

    # Save final summary
    summary = {
        'mAP50': float(metrics.box.map50),
        'mAP50_95': float(metrics.box.map),
        'end_time': datetime.now().isoformat(),
        'work_dir': os.path.abspath(work_dir),
    }
    summary_path = os.path.join(work_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info(f'Summary saved: {summary_path}')
    logger.info(f'All outputs in: {os.path.abspath(work_dir)}')


if __name__ == '__main__':
    main()
