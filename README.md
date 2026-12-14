# yolov8模型训练MOT20数据集  行人多目标跟踪计数数据集的训练及应用   如何根据mot20数据集 来实现行人目标识别，行人追踪，行人的计数
@[toc]

MOT20数据集 xml和txt格式标注![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4f7889e730f74bfa917e400919710a18.png)

**可用于目标识别，行人追踪，行人计数等方面
标签的数量为： person: 931282
标签类别如下： ['person']
训练视频 8931 帧（带标签），测试视频 4479 帧（无标签）。
yolo可用**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6de819fa4c6d474bbbd312a6b1581e95.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4459de037d40484784812c27536f7bf1.png)
使用YOLOv8在MOT20数据集上进行目标识别、行人追踪和行人计数，按照以下步骤操作：数据准备与预处理、创建`data.yaml`文件、环境搭建、模型训练、推理与部署、性能评估以及模型导出。
以下是详细的指南和代码示例。
代码示例仅供参考学习。

### 1. 数据准备与预处理

首先，确保数据集已经按照YOLO格式组织好。MOT20数据集提供了XML和TXT两种格式的标签，但YOLO需要的是特定格式的TXT标签文件。需要将MOT20的标签转换为YOLO所需的格式：

- 每张图片对应一个TXT文件，文件名与图片相同，仅扩展名为`.txt`。
- 每行代表一个对象，格式如下：
  ```
  class_id center_x center_y width height
  ```
  其中`center_x`, `center_y`, `width`, 和 `height`都是相对于图像宽度和高度的比例值（范围从0到1）。

假设已经有了正确的数据集结构：

```
mot20_dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

### 2. 创建 `data.yaml` 文件

在项目根目录下创建一个 `data.yaml` 文件，用于定义数据集路径、类别数量及名称等信息。内容如下：

```yaml
train: ./mot20_dataset/images/train
val: ./mot20_dataset/images/val

nc: 1 # 类别数量
names: ['person'] # 类别名称
```

### 3. 环境搭建

安装必要的依赖库，特别是Ultralytics YOLOv8：

```bash
pip install ultralytics opencv-python
```

### 4. 模型训练

加载YOLOv8并使用上面创建的`data.yaml`进行模型训练。下面是一个简单的Python脚本示例：

```python
from ultralytics import YOLO

# 加载YOLOv8模型，可以选择不同尺寸如'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (extra-large)
model = YOLO('yolov8n.yaml')  # 或者直接加载预训练模型例如 'yolov8n.pt'

# 开始训练
results = model.train(data='path/to/data.yaml', epochs=100, imgsz=640, batch=16)

# 注意：可以根据需要调整参数，比如增加epoch数量、修改学习率等
```

### 5. 推理与部署

完成训练后，可以使用模型对新的图像或视频流进行推理。这里提供了一个简单的例子，演示如何对单张图像进行检测：

```python
import cv2

def detect_person(image_path):
    # 读取图像
    img = cv2.imread(image_path)
    
    # 使用模型进行预测
    results = model(img)  # 返回的结果包含边界框、置信度等信息
    
    for result in results:
        boxes = result.boxes  # 获取所有检测到的对象的边界框
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), int(box.cls.item())]
            label = model.names[class_id]  # 根据class_id获取类别名称
            
            print(f"Detected {label} at ({x1}, {y1}) - ({x2}, {y2}), Confidence: {confidence}")
            
            # 在原图上绘制边界框和标签
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(img, f'{label}: {confidence:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    
    # 显示结果图像
    cv2.imshow('Person Detection', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

对于实时视频流（比如无人机实时传输的视频），可以对上述代码稍作修改，以从摄像头或视频文件中读取帧并进行检测：

```python
cap = cv2.VideoCapture('video.mp4')  # 或者使用数字索引如0来捕获摄像头视频流

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 使用模型进行预测
    results = model(frame)
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2, confidence, class_id = box.xyxy.tolist() + [box.conf.item(), int(box.cls.item())]
            label = model.names[class_id]
            
            # 绘制边界框和标签
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f'{label}: {confidence:.2f}', (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    
    # 显示帧
    cv2.imshow('Person Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

#

### 7. 模型导出

如果你想将模型导出为其他格式（如ONNX），以便于部署在不同的环境中，可以使用以下命令：

```bash
yolo export model=path/to/best.pt format=onnx
```

支持的格式包括：`onnx`, `engine(TensorRT)`, `coreml`, `tflite`, `pb(tensorflow)` 等。

### 行人追踪与计数

对于行人追踪和计数，你可以基于YOLO检测结果进一步实现。一个简单的方法是使用SORT（Simple Online and Realtime Tracking）算法结合YOLO的检测结果来进行追踪。此外，通过记录每个轨迹的进入和离开屏幕区域的次数，可以实现行人计数功能。

### 总结

以上指南展示了如何基于训练好的YOLOv8权重文件建立一个深度学习系统用于MOT20数据集的目标识别、行人追踪和行人计数。涵盖了数据准备与预处理、创建`data.yaml`配置文件、环境搭建、模型训练、推理与部署、性能评估以及模型导出等环节
以上文字及代码仅供参考学习使用。
