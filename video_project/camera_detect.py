from ultralytics import YOLO
import cv2
import numpy as np

# -------------------------- 核心配置 --------------------------
# 加载训练好的情绪分类模型（替换成你的best.pt路径）
MODEL_PATH = r'D:\desktop_3\SRTP\runs\classify\runs\cls\yolov8n_cls_train\weights\best.pt'
# 摄像头编号（0=默认摄像头，多摄像头试1/2）
CAMERA_ID = 0
# 画面分辨率（降低可提升速度）
WIDTH, HEIGHT = 640, 480
# 人脸检测模型（OpenCV自带，无需额外下载）
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# -------------------------- 初始化 --------------------------
# 加载YOLOv8情绪分类模型（强制CPU）
model = YOLO(MODEL_PATH)
model.to('cpu')

# 打开摄像头
cap = cv2.VideoCapture(CAMERA_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

# 检查摄像头是否正常
if not cap.isOpened():
    raise Exception("❌ 无法打开摄像头，请检查设备连接或是否被占用")

print("✅ 情绪识别摄像头已启动 | 按 'q' 退出 | 按 'esc' 全屏/退出全屏")

# -------------------------- 实时识别主循环 --------------------------
while True:
    # 读取摄像头帧
    ret, frame = cap.read()
    if not ret:
        print("❌ 无法读取摄像头画面，退出...")
        break

    # 镜像翻转画面（符合人眼习惯）
    frame = cv2.flip(frame, 1)
    # 转灰度图（用于人脸检测，提升速度）
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. 检测人脸（返回人脸坐标：x, y, w, h）
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,  # 检测尺度缩放
        minNeighbors=5,   # 过滤误检
        minSize=(30, 30)  # 最小人脸尺寸
    )

    # 2. 对每个人脸进行情绪分类
    for (x, y, w, h) in faces:
        # 扩大人脸框（避免裁剪到人脸边缘）
        x1 = max(0, x - 20)
        y1 = max(0, y - 20)
        x2 = min(WIDTH, x + w + 20)
        y2 = min(HEIGHT, y + h + 20)
        
        # 裁剪人脸区域（用于情绪分类）
        face_roi = frame[y1:y2, x1:x2]
        
        # 3. 用YOLOv8预测情绪
        results = model(face_roi, device='cpu', verbose=False)  # verbose=False关闭终端输出
        # 提取最高置信度的情绪类别和置信度
        top1_idx = results[0].probs.top1
        emotion = results[0].names[top1_idx]
        confidence = results[0].probs.top1conf.item()

        # 4. 绘制可视化元素
        # 画人脸矩形框（绿色，线宽2）
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 绘制情绪文本背景（半透明黑色）
        text = f"{emotion} ({confidence:.2f})"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x = x1
        text_y = y1 - 10 if y1 - 10 > 10 else y1 + h + 25  # 避免文字超出画面
        # 半透明背景框
        cv2.rectangle(
            frame, 
            (text_x, text_y - text_size[1] - 5),
            (text_x + text_size[0] + 5, text_y + 5),
            (0, 0, 0), 
            -1  # 填充背景
        )
        # 白色文字显示情绪
        cv2.putText(
            frame, text, (text_x + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
        )

    # 显示画面
    cv2.imshow("实时情绪识别 (按q退出)", frame)

    # 按键控制：q退出，esc全屏
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == 27:  # ESC键
        cv2.setWindowProperty("实时情绪识别 (按q退出)", cv2.WND_PROP_FULLSCREEN, 
                              cv2.WINDOW_FULLSCREEN if cv2.getWindowProperty("实时情绪识别 (按q退出)", cv2.WND_PROP_FULLSCREEN) == 0 else cv2.WINDOW_NORMAL)

# -------------------------- 释放资源 --------------------------
cap.release()
cv2.destroyAllWindows()
print("🔚 情绪识别已退出")