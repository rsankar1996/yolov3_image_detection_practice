# yolov3_image_detection_practice

The scripts created as part of this repo is not my own work. I have used AI chatbots to create a working model and understand the same. The purpose of this repo is on learning how all these works.

Download the model 'yolov3-12.onnx' from https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/yolov3 and place it in models/ folder.

**Installing the requirements**
--------------------------------

The document `requirements.txt` contains the required packages for this repository. Follow the below command for getting those requirements.

```
pip install -r requirements.txt
```

**inspect_onnx.py**
-------------------

yolov3-12.onnx contains a trained neural network, but following points are unknown for a user:

* What input name the model expects
* What input shape the model expects
* Whether the image should be NCHW or NHWC
* What output name it has
* What the output shape means etc...

Think of this flow:

Input --> ONNX Model --> Output

The inspect script helps to understand the input and output here.

`onnxruntime` is a library which can load and run an onnxmodel. Now to understand the script:  

`onnxruntime.InferenceSession` will create a runtime onnx inference session. Generally an inference session means creating a session which can load and infer a model. The provider parameter `CPUExecutionProvider` indicates the model is run using CPU.

The line `session.get_providers()` get the selected session provider and print the value. Here it is CPU. Upon executing this script, you will see something like this:

```
ONNX Runtime providers:
['CPUExecutionProvider']
```

session.get_input and session.get_output will fetch the details about input and output tensors.

```
Model inputs:
Input 0
  name : input_1
  shape: ['unk__576', 3, 'unk__577', 'unk__578']
  type : tensor(float)
Input 1
  name : image_shape
  shape: ['unk__579', 2]
  type : tensor(float)
```

inp.name : Input tensor name  
    - These names are important, during inference, these exact names are used to feed data.  
    - If you use a wrong inference name, it may fail.  
inp.shape: Expected input tensor shape  
    - The shape may be in NCHW or NHCW format.  
    - A tensor with ['unk__576', 3, 'unk__577', 'unk__578'] might be representing NCHW - [batch, channels, height, width]  
    - 3 means, 3 colour channels Red Green Blue  
    - Unknown values unk__577... means dynamic values means the model will not force a fixed batch size or width  
    - But this specific Yolov3-12 uses 416 x 416 pictures  
inp.type : Input tensor data type  
    - if it is float, it means the input must be in float data type.  
    - The pixel values should be converted into float32 and normalize into 0.0 to 1.0 range  

```
Model outputs:
Output 0
  name : yolonms_layer_1/ExpandDims_1:0
  shape: [1, 'unk__581', 4]
  type : tensor(float)
Output 1
  name : yolonms_layer_1/ExpandDims_3:0
  shape: [1, 80, 'unk__584']
  type : tensor(float)
Output 2
  name : yolonms_layer_1/concat_2:0
  shape: ['unk__585', 3]
  type : tensor(int32)
````

out.name : Output tensor name  
out.shape: Expected Output tensor shape  
    - for output0, [1, 'unk__581', 4] means [batch, number_of_boxes, 4]. 4 represents the bounding box coordinates.  
    - for output1, [1, 80, 'unk__584'] means [batch, number_of_classes, number_of_boxes]  
    - for output2, ['unk__585', 3] means [number_of_detections, 3]  
out.type : Output tensor data type  

**Basically the inspect script does the following works:**

```
1. Read the model path from command line
2. Load ONNX model
3. Ask model, what model input do you need?
4. Ask model, what outputs do you provide?
5. Print name shape and types
```

**How to run the inference script:**

```
python3 detect_image.py --model models/yolov3-12.onnx --image images/test.jpg --classes classes.txt --output output/result.jpg --conf 0.5
```
