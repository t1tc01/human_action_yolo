"""
Run YOLOv8 inference on a video with bounding boxes, class labels, and track IDs.

Usage:
    python inference.py \
        --model runs/detect/train/weights/best.pt \
        --source input_video.mp4 \
        --output output_video.mp4

    # Adjust confidence and tracker
    python inference.py \
        --model runs/detect/train/weights/best.pt \
        --source input_video.mp4 \
        --output output_video.mp4 \
        --conf 0.5 \
        --tracker bytetrack

Requirements:
    pip install ultralytics opencv-python
"""

import argparse
import cv2
from ultralytics import YOLO


# Colors per class (BGR)
COLORS = [
    (0, 255, 0),    # green  - class 0
    (0, 0, 255),    # red    - class 1
    (255, 0, 0),    # blue   - class 2
    (0, 255, 255),  # yellow - class 3
    (255, 0, 255),  # magenta
    (255, 255, 0),  # cyan
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='YOLOv8 video inference with tracking')
    parser.add_argument(
        '--model', required=True,
        help='Path to trained YOLO model weights (.pt)')
    parser.add_argument(
        '--source', required=True,
        help='Input video path')
    parser.add_argument(
        '--output', required=True,
        help='Output video path')
    parser.add_argument(
        '--conf', type=float, default=0.4,
        help='Confidence threshold (default: 0.4)')
    parser.add_argument(
        '--iou', type=float, default=0.5,
        help='IoU threshold for NMS (default: 0.5)')
    parser.add_argument(
        '--tracker', type=str, default='bytetrack',
        choices=['bytetrack', 'botsort'],
        help='Tracker type (default: bytetrack)')
    parser.add_argument(
        '--imgsz', type=int, default=640,
        help='Inference image size (default: 640)')
    parser.add_argument(
        '--device', type=str, default='0',
        help='Device: 0, 1, cpu (default: 0)')
    parser.add_argument(
        '--show', action='store_true',
        help='Show video while processing')
    return parser.parse_args()


def draw_detections(frame, boxes, names):
    """Draw bounding boxes with track ID and label on frame."""
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label_name = names.get(cls_id, str(cls_id))
        color = COLORS[cls_id % len(COLORS)]

        # Track ID
        track_id = int(box.id[0]) if box.id is not None else -1

        # Label text
        if track_id >= 0:
            text = f'ID:{track_id} {label_name} {conf:.2f}'
        else:
            text = f'{label_name} {conf:.2f}'

        # Draw bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    cv2.LINE_AA)

    return frame


def main():
    args = parse_args()

    model = YOLO(args.model)
    names = model.names

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f'Error: cannot open video {args.source}')
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

    print(f'Input:  {args.source} ({w}x{h} @ {fps:.1f}fps, {total_frames} frames)')
    print(f'Output: {args.output}')
    print(f'Model:  {args.model}')
    print(f'Classes: {names}')

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 100 == 0 or frame_idx == 1:
            print(f'  Frame {frame_idx}/{total_frames}', flush=True)

        # Run tracking
        results = model.track(
            frame,
            persist=True,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            tracker=f'{args.tracker}.yaml',
            verbose=False,
        )

        if results and results[0].boxes is not None:
            frame = draw_detections(frame, results[0].boxes, names)

        out.write(frame)

        if args.show:
            cv2.imshow('YOLO Inference', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f'Done! Processed {frame_idx} frames -> {args.output}')


if __name__ == '__main__':
    main()
