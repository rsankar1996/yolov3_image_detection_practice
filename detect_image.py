import argparse
import os

import cv2
import numpy as np
import onnxruntime as ort


def load_classes(classes_path):
    with open(classes_path, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]
    return classes


def preprocess_image(image_bgr, input_size):
    """
    YOLOv3 ONNX model expects:
    - RGB image
    - resized to input_size x input_size
    - float32
    - normalized to 0.0 - 1.0
    - NCHW format: [1, 3, H, W]
    """

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(
        image_rgb,
        (input_size, input_size),
        interpolation=cv2.INTER_LINEAR
    )

    image_float = resized.astype(np.float32) / 255.0

    # HWC to CHW
    image_chw = np.transpose(image_float, (2, 0, 1))

    # CHW to NCHW
    image_nchw = np.expand_dims(image_chw, axis=0)

    return image_nchw


def draw_detection(image, box, class_name, score, color):
    """
    boxes from this YOLOv3 ONNX model are usually:
    [y1, x1, y2, x2]
    """

    h, w = image.shape[:2]

    y1, x1, y2, x2 = box

    x1 = int(max(0, min(w - 1, x1)))
    y1 = int(max(0, min(h - 1, y1)))
    x2 = int(max(0, min(w - 1, x2)))
    y2 = int(max(0, min(h - 1, y2)))

    label = f"{class_name}: {score:.2f}"

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    label_size, baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        1
    )

    label_y1 = max(y1, label_size[1] + 10)

    cv2.rectangle(
        image,
        (x1, label_y1 - label_size[1] - 10),
        (x1 + label_size[0] + 5, label_y1 + baseline - 5),
        color,
        -1
    )

    cv2.putText(
        image,
        label,
        (x1 + 2, label_y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )


def run_detection(
    model_path,
    image_path,
    classes_path,
    output_path,
    input_size,
    confidence_threshold
):
    classes = load_classes(classes_path)

    print("[INFO] Loading model...")
    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )

    input_names = [inp.name for inp in session.get_inputs()]
    output_names = [out.name for out in session.get_outputs()]

    print("[INFO] Model inputs:")
    for inp in session.get_inputs():
        print(f"  {inp.name}: {inp.shape}, {inp.type}")

    print("[INFO] Model outputs:")
    for out in session.get_outputs():
        print(f"  {out.name}: {out.shape}, {out.type}")

    print("[INFO] Reading image...")
    image_bgr = cv2.imread(image_path)

    if image_bgr is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    original_h, original_w = image_bgr.shape[:2]

    input_tensor = preprocess_image(image_bgr, input_size)

    image_shape = np.array(
        [[original_h, original_w]],
        dtype=np.float32
    )

    feed = {
        input_names[0]: input_tensor,
        input_names[1]: image_shape
    }

    print("[INFO] Running inference...")
    outputs = session.run(output_names, feed)

    boxes = outputs[0]
    scores = outputs[1]
    indices = outputs[2]

    print("[INFO] Raw output shapes:")
    print("  boxes  :", boxes.shape)
    print("  scores :", scores.shape)
    print("  indices:", indices.shape)

    result_image = image_bgr.copy()

    detection_count = 0

    # indices shape: [num_detections, 3]
    # each row: [batch_index, class_index, box_index]
    for idx in indices:
        batch_index = int(idx[0])
        class_index = int(idx[1])
        box_index = int(idx[2])

        score = float(scores[batch_index, class_index, box_index])

        if score < confidence_threshold:
            continue

        box = boxes[batch_index, box_index]

        if class_index < len(classes):
            class_name = classes[class_index]
        else:
            class_name = f"class_{class_index}"

        color = (
            int(37 * class_index % 255),
            int(17 * class_index % 255),
            int(29 * class_index % 255)
        )

        draw_detection(
            result_image,
            box,
            class_name,
            score,
            color
        )

        detection_count += 1

        print(
            f"[DETECTION] {class_name} "
            f"score={score:.3f} "
            f"box={box}"
        )

    print(f"[INFO] Total detections: {detection_count}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cv2.imwrite(output_path, result_image)

    print(f"[INFO] Saved output image to: {output_path}")

    cv2.imshow("YOLOv3 ONNX Detection", result_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="models/yolov3-12.onnx",
        help="Path to YOLOv3 ONNX model"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to input image"
    )

    parser.add_argument(
        "--classes",
        default="classes.txt",
        help="Path to classes.txt"
    )

    parser.add_argument(
        "--output",
        default="outputs/result.jpg",
        help="Path to save output image"
    )

    parser.add_argument(
        "--input-size",
        type=int,
        default=416,
        help="YOLOv3 input size. Usually 416."
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold"
    )

    args = parser.parse_args()

    run_detection(
        model_path=args.model,
        image_path=args.image,
        classes_path=args.classes,
        output_path=args.output,
        input_size=args.input_size,
        confidence_threshold=args.conf
    )


if __name__ == "__main__":
    main()
