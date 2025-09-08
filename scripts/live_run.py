from ultralytics import YOLO



import pyrealsense2 as rs
import numpy as np
import cv2
import time
import argparse
from ultralytics import YOLO

# Configuration flags
HIGH_RESOLUTION_LOW_FPS = True
LOW_EXPOSURE = True

def parse_args():
    """Parses command-line arguments for YOLO detection experimentation."""
    parser = argparse.ArgumentParser(
        description="RealSense + YOLOv8 Ball Detection with adjustable parameters."
    )
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference resolution for YOLO (default: 640).")
    parser.add_argument("--upsample-factor", type=float, default=1.0,
                        help="Factor by which to resize frames before YOLO (1.0 = no upsampling).")
    parser.add_argument("--conf-thres", type=float, default=0.25,
                        help="Confidence threshold for YOLO detections (default: 0.25).")
    parser.add_argument("--iou-thres", type=float, default=0.45,
                        help="IoU threshold for YOLO NMS (default: 0.45).")
    return parser.parse_args()

def main():
    args = parse_args()
    imgsz = 1280#args.imgsz
    upsample_factor = args.upsample_factor
    conf_thres = args.conf_thres
    iou_thres = args.iou_thres

    # Initialize the RealSense pipeline and configuration
    pipeline = rs.pipeline()
    align_to = rs.stream.color
    align = rs.align(align_to)
    config = rs.config()

    if HIGH_RESOLUTION_LOW_FPS:
        fps = 30
        width, height = 1280, 720
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    else:
        fps = 90
        width, height = 640, 360
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    # Start the RealSense pipeline
    print("Starting RealSense pipeline...")
    profile = pipeline.start(config)
    device = profile.get_device()
    print(f"Using device: {device.get_info(rs.camera_info.name)}")

    # Optionally set a low exposure for the RGB sensor
    if LOW_EXPOSURE:
        sensors = device.query_sensors()
        for sensor in sensors:
            sensor_name = sensor.get_info(rs.camera_info.name)
            # Adjust exposure for the RGB camera (name may vary)
            if "RGB" in sensor_name:
                sensor.set_option(rs.option.exposure, 100.0)
                break

    # Load the YOLOv8 model (using the COCO-trained weights)
    try:
        model = YOLO("/home/frank/Documents/ArtificialDatasets//runs/detect/train2/weights/best.pt")#yolov8x.pt
        print(model.names)
    except Exception as e:
        print("Error loading YOLO model:", e)
        pipeline.stop()
        return

    # Retrieve class names from the model (COCO classes)
    class_names = model.names

    # Create a window for displaying the annotated frames
    cv2.namedWindow("YOLO Ball Detection", cv2.WINDOW_AUTOSIZE)

    print(f"Running YOLO with imgsz={imgsz}, upsample_factor={upsample_factor}, "
          f"conf_thres={conf_thres}, iou_thres={iou_thres}...")

    try:
        while True:
            # Wait for a new set of frames and align them
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            if not color_frame:
                continue

            # Convert the color frame to a NumPy array (BGR)
            color_image = np.asanyarray(color_frame.get_data())

            # Convert BGR (OpenCV default) to RGB for YOLO inference
            color_image_rgb = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)

            # Optionally upsample before inference
            if upsample_factor != 1.0:
                new_w = int(color_image_rgb.shape[1] * upsample_factor)
                new_h = int(color_image_rgb.shape[0] * upsample_factor)
                # Resize to the upsampled dimension
                color_image_rgb_up = cv2.resize(color_image_rgb, (new_w, new_h),
                                                interpolation=cv2.INTER_LINEAR)
            else:
                color_image_rgb_up = color_image_rgb

            # Run YOLO inference with user-adjustable params
            results = model.predict(
                source=color_image_rgb_up,
                conf=conf_thres,
                iou=iou_thres,
                imgsz=imgsz
            )

            # Create a copy to draw the bounding boxes on (BGR image)
            annotated_img = color_image.copy()

            # Process the detections for each result batch
            for r in results:
                if not hasattr(r, 'boxes'):
                    continue
                for box in r.boxes:
                    # Retrieve class id, confidence, and bounding box coordinates
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    cls_name = class_names.get(cls_id, "Unknown")

                    # We only draw 'sports ball' (COCO label)
                    if cls_name == "sports ball" and conf >= conf_thres:
                        # The YOLOv8 box format: [x1, y1, x2, y2]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                        # If upsampled, scale coords back to original size
                        if upsample_factor != 1.0:
                            x1 /= upsample_factor
                            y1 /= upsample_factor
                            x2 /= upsample_factor
                            y2 /= upsample_factor

                        # Convert them to int for drawing
                        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                        # Draw the bounding box on the original image
                        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        label = f"{cls_name} {conf:.2f}"
                        cv2.putText(annotated_img, label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Display the annotated frame
            cv2.imshow("YOLO Ball Detection", annotated_img)

            # Break loop on 'q' key press
            key = cv2.waitKey(1)
            if key & 0xFF == ord("q"):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()