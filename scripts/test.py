import matplotlib.pyplot as plt
from ultralytics import YOLO
import numpy as np

model = YOLO('/home/frank/Documents/ArtificialDatasets/runs/detect/train2/weights/best.pt')  # Load a pretrained YOLOv8 model
#./runs/detect/train4/weights/best.pt
#./runs/detect/train5/weights/best.pt
#./runs/detect/train6/weights/best.pt
# yolov8n.pt
# model = YOLO('
results = model.val(data='/home/frank/Documents/ArtificialDatasets/Training/test.yaml', split = 'test')

# print("metrics.box.map: ",metrics.box.map)
# print("metrics.box.map50: ",metrics.box.map50)
# print("metrics.box.map75: ",metrics.box.map75)
# all_ap = np.array(results.box.all_ap)  # Shape: (num_classes, 10)

# # Take the mean across all classes to get per-IoU AP
# if all_ap.size == 0:
#     raise ValueError("No AP data found. Check your dataset and predictions.")

# map_per_iou = all_ap.mean(axis=0)
# iou_thresholds = np.linspace(0.5, 0.95, num=10)

# plt.figure(figsize=(8, 5))
# plt.plot(iou_thresholds, map_per_iou, marker='o')
# plt.title("Mean Average Precision vs IoU Threshold")
# plt.xlabel("IoU Threshold")
# plt.ylabel("Average Precision (AP)")
# plt.ylim(0, 1)
# plt.grid(True)
# plt.savefig("map_vs_iou.png")
# print("Plot saved to map_vs_iou.png")