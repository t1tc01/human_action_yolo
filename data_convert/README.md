## Option 1: xAnylabeling -> YOLO
```
python data_convert/yolo_convert.py \
    --root /mnt/c/Users/tults/Downloads/HumanPoseAVADataset \
    --output /mnt/c/Users/tults/Project/human_action_yolo/data \
    --labels wrong_uniform dangerous_object \
    --val-ratio 0.2 \
    --copy-images
```

## Option 2: merger data

```
python data_convert/merge_and_balance.py \
    --xanylabel-root /mnt/c/Users/tults/Downloads/HumanPoseAVADataset \
    --gunknife-root /mnt/c/Users/tults/Downloads/HumanPoseAVADataset/combined_gunsnknifes \
    --output /mnt/c/Users/tults/Project/human_action_yolo/data \
    --val-ratio 0.2
```
```
python data_convert/label_metric.py --data data
```

## Data metric
 python data_convert/merge_and_balance.py \
>     --xanylabel-root /mnt/c/Users/tults/Downloads/HumanPoseAVADataset \
>     --gunknife-root /mnt/c/Users/tults/Downloads/HumanPoseAVADataset/combined_gunsnknifes \
>     --output /mnt/c/Users/tults/Project/human_action_yolo/data \
>     --val-ratio 0.2
Scanning X-AnyLabeling data...
  X-AnyLabeling wrong_uniform:    4573
  X-AnyLabeling dangerous_object: 409
Scanning guns/knifes data...
  Guns/knifes total: 8065

Balancing:
  Target per class:   ~4573
  wrong_uniform:      4573
  dangerous_object:   4573 (409 xanylabel + 4164 guns/knifes)

Split: Train=7317, Val=1829
  [train] 500/7317
  [train] 1000/7317
  [train] 1500/7317
  [train] 2000/7317
  [train] 2500/7317
  [train] 3000/7317
  [train] 3500/7317
  [train] 4000/7317
  [train] 4500/7317
  [train] 5000/7317
  [train] 5500/7317
  [train] 6000/7317
  [train] 6500/7317
  [train] 7000/7317
  [train] 7317/7317
  [val] 500/1829
  [val] 1000/1829
  [val] 1500/1829
  [val] 1829/1829

Written: Train=7255, Val=1819
Saved /mnt/c/Users/tults/Project/human_action_yolo/data/data.yaml
Done!

=== TRAIN SET ===
Total images:       7253
Empty images:       0
Total bounding boxes: 8730

Class ID   | Label                     | Count      | Ratio     
------------------------------------------------------------
0          | wrong_uniform             | 4729       | 54.17%    
1          | dangerous_object          | 4001       | 45.83%    

=== VAL SET ===
Total images:       1818
Empty images:       0
Total bounding boxes: 2181

Class ID   | Label                     | Count      | Ratio     
------------------------------------------------------------
0          | wrong_uniform             | 1215       | 55.71%    
1          | dangerous_object          | 966        | 44.29%    

=== COMBINED (train + val) ===
Total bounding boxes: 10911

Class ID   | Label                     | Count      | Ratio     
------------------------------------------------------------
0          | wrong_uniform             | 5944       | 54.48%    
1          | dangerous_object          | 4967       | 45.52% 