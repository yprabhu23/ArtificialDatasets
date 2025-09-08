import json
import random
import argparse
import os
# import wandb
from ultralytics import YOLO

# wandb.login(key="fbef6155337985e95907cb3194d630cea8229589")

model = YOLO('yolov8n.pt')  # Load a pretrained YOLOv8 model

model.train(data='/home/frank/Documents/ArtificialDatasets/Training/coco8.yaml', epochs = 300, 
imgsz = [640, 480], batch = 64, device = 0, optimizer = 'AdamW')