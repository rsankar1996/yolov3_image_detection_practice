# yolov3_image_detection_practice

Download the model 'yolov3-12.onnx' from https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/yolov3 and place it in models/ folder.

How to run the script:

```
python3 detect_image.py --model models/yolov3-12.onnx --image images/test.jpg --classes classes.txt --output output/result.jpg --conf 0.5
```
