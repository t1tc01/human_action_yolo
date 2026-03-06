# Quick start with YOLOv8 nano (fastest)
python train.py --data data/data.yaml --model yolov8n.pt --epochs 100

# Better accuracy with YOLOv8 small
python train.py --data data/data.yaml --model yolov8s.pt --epochs 200 --batch 16

# Resume from checkpoint
python train.py --resume runs/detect/train/weights/last.pt

# Inference
python inference.py \
    --model runs/detect/train/weights/best.pt \
    --source input_video.mp4 \
    --output output_video.mp4


python inference.py     --model runs/detect/work_dirs/20260305_230631/train/weights/best.pt     --source /mnt/c/Users/tults/Downloads/HumanPoseAVADataset/knife_video.mp4     --output /mnt/c/Users/tults/Project/human_action_yolo/output_knife_video.mp4     --conf 0.4