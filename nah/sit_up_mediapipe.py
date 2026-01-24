# MediaPipe 骨架格式關鍵點對應
# 0: 鼻子
# 1: 左眼內側
# 2: 左眼
# 3: 左眼外側
# 4: 右眼內側
# 5: 右眼
# 6: 右眼外側
# 7: 左耳
# 8: 右耳
# 9: 嘴巴左側
# 10: 嘴巴右側
# 11: 左肩
# 12: 右肩
# 13: 左肘
# 14: 右肘
# 15: 左手腕
# 16: 右手腕
# 17: 左小指
# 18: 右小指
# 19: 左食指
# 20: 右食指
# 21: 左拇指
# 22: 右拇指
# 23: 左髖
# 24: 右髖
# 25: 左膝
# 26: 右膝
# 27: 左腳踝
# 28: 右腳踝
# 29: 左腳跟
# 30: 右腳跟
# 31: 左腳尖
# 32: 右腳尖

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import urllib.request
import os

# 下載模型檔案（如果不存在）
model_path = "pose_landmarker_heavy.task"
if not os.path.exists(model_path):
    print("正在下載 MediaPipe Pose 模型...")
    url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
    urllib.request.urlretrieve(url, model_path)
    print("模型下載完成！")

# 初始化 MediaPipe Pose (新版 API)
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
pose = vision.PoseLandmarker.create_from_options(options)

# ====== 讀取影片 ======
video_path = r"C:\Users\WayneKu\Desktop\project_2\video\test3.mp4"  # 影片路徑
cap = cv2.VideoCapture(video_path)

# ====== 輸出影片設定 ======
output_path = "done_mediapipe.avi"
fourcc = cv2.VideoWriter_fourcc(*"XVID")
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

# ====== 骨架連接定義（MediaPipe 格式）======
SKELETON_CONNECTIONS = [
    (11, 13), (13, 15),   # 左臂
    (12, 14), (14, 16),   # 右臂
    (11, 12),             # 雙肩
    (23, 24),             # 雙髖
    (11, 23), (12, 24),   # 軀幹
    (23, 25), (25, 27),   # 左腿
    (24, 26), (26, 28)    # 右腿
]

# ====== EMA 平滑類別 ======
class EMAFilter:
    """指數移動平均 (Exponential Moving Average) 濾波器"""
    def __init__(self, alpha=0.3):
        """
        alpha: 平滑係數 (0-1)
               越小越平滑（新數據影響較小）
               越大越靈敏（新數據影響較大）
        """
        self.alpha = alpha
        self.prev_value = None
    
    def update(self, new_value):
        """EMA 公式: EMA_t = alpha * new_value + (1 - alpha) * EMA_{t-1}"""
        if self.prev_value is None:
            self.prev_value = new_value
        else:
            self.prev_value = self.alpha * new_value + (1 - self.alpha) * self.prev_value
        return self.prev_value
    
    def reset(self):
        self.prev_value = None

# ====== 關鍵點 EMA 濾波器 ======
EMA_ALPHA = 0.3  # EMA 平滑係數，可調整 (0.1-0.5)
ema_keypoints = None  # 將在偵測到第一個人體後初始化

def apply_ema_to_keypoints(keypoints_np, ema_filters):
    """對所有關鍵點套用 EMA 平滑"""
    smoothed = np.zeros_like(keypoints_np)
    for i in range(len(keypoints_np)):
        smoothed[i] = ema_filters[i].update(keypoints_np[i])
    return smoothed

def init_ema_filters(num_keypoints, alpha=EMA_ALPHA):
    """初始化 EMA 濾波器陣列"""
    return [EMAFilter(alpha) for _ in range(num_keypoints)]

# ====== 從 MediaPipe 結果取得關鍵點 ======
def get_keypoints_from_mediapipe(results, frame_width, frame_height):
    """從 MediaPipe 結果中取得關鍵點座標"""
    if not results.pose_landmarks or len(results.pose_landmarks) == 0:
        return None
    
    landmarks = results.pose_landmarks[0]  # 取得第一個人的關鍵點
    keypoints = []
    
    for landmark in landmarks:
        x = landmark.x * frame_width
        y = landmark.y * frame_height
        keypoints.append([x, y])
    
    return np.array(keypoints)

# ====== 主迴圈 ======
sit_up_count = 0
state = "up"
shoulder_y_buffer = None  # 初始化為 None，等偵測到人體後再設定

# ====== 在前幾幀中尋找人體來初始化 ======
print("正在尋找人體...")
initial_frame_count = 0
initial_keypoints = None
initial_frames = []  # 儲存初始幀，稍後寫入輸出

while initial_keypoints is None and initial_frame_count < 30:
    ret, frame = cap.read()
    if not ret:
        print("無法讀取影片")
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        exit()
    
    initial_frames.append(frame.copy())
    initial_frame_count += 1
    timestamp_ms = int(initial_frame_count * 1000 / fps)
    
    # MediaPipe 需要 RGB 格式
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    results = pose.detect_for_video(mp_image, timestamp_ms)
    
    initial_keypoints = get_keypoints_from_mediapipe(results, w, h)
    if initial_keypoints is not None:
        print(f"在第 {initial_frame_count} 幀偵測到人體")
        # 初始化 EMA 濾波器
        ema_keypoints = init_ema_filters(len(initial_keypoints), EMA_ALPHA)
        # 套用 EMA 平滑
        keypoints_np = apply_ema_to_keypoints(initial_keypoints, ema_keypoints)
        # MediaPipe 關鍵點索引對應
        # 左肘: 13, 左肩: 11, 左髖: 23, 左膝: 25, 左腳踝: 27
        left_elbow_x = keypoints_np[13][0]
        left_shoulder_y = keypoints_np[11][1]
        left_hips_y = keypoints_np[23][1]
        left_hips_x = keypoints_np[23][0]
        calf_length = abs(keypoints_np[25][1] - keypoints_np[27][1])  # 小腿長度
        shoulder_y_buffer = calf_length / 3  # 小腿長度的三分之一
        left_shoulder_y_with_buffer = left_shoulder_y + shoulder_y_buffer

if initial_keypoints is None:
    print("在前30幀中無法偵測到人體")
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    exit()

# 將初始幀寫入輸出
for f in initial_frames:
    out.write(f)

frame_count = initial_frame_count
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    timestamp_ms = int(frame_count * 1000 / fps)  # 計算時間戳記

    # MediaPipe 需要 RGB 格式
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    results = pose.detect_for_video(mp_image, timestamp_ms)

    raw_keypoints = get_keypoints_from_mediapipe(results, w, h)
    if raw_keypoints is None:
        out.write(frame)
        continue

    # 套用 EMA 平滑
    keypoints_np = apply_ema_to_keypoints(raw_keypoints, ema_keypoints)

    # MediaPipe 關鍵點索引對應
    left_elbow_x = keypoints_np[13][0]
    left_shoulder_y = keypoints_np[11][1]
    left_hips_y = keypoints_np[23][1]
    left_hips_x = keypoints_np[23][0]
    left_shoulder_y_with_buffer = left_shoulder_y + shoulder_y_buffer

    # 數字越小 代表他在影片裡的位置越高
    if left_elbow_x >= left_hips_x:  # 往上動作
        if state == "up":
            state = "down"

    if left_shoulder_y_with_buffer > left_hips_y:   # 往下動作
        if state == "down":
            sit_up_count += 1
            state = "up"

    cv2.putText(frame, "sit up count amount = " + str(sit_up_count), (10, 800), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "state = " + state, (10, 840), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, "left_hips_x = " + str(left_hips_x), (10, 880), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"elbow_x = {left_elbow_x:.2f}", (10, 920), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"shoulder_y = {left_shoulder_y:.2f}", (10, 960), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"left_hips_y = {left_hips_y:.2f}", (10, 1000), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"left_shoulder_y_with_buffer = {left_shoulder_y_with_buffer:.2f}", (10, 1040), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # === 畫關節點 ===
    for (x, y) in keypoints_np.astype(int):
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)  # 白色圓點

    # === 畫骨架線 ===
    for start_idx, end_idx in SKELETON_CONNECTIONS:
        x1, y1 = keypoints_np[start_idx].astype(int)
        x2, y2 = keypoints_np[end_idx].astype(int)
        cv2.line(frame, (x1, y1), (x2, y2), (100, 255, 255), 2)  # 淺黃線

    # 顯示與輸出
    cv2.imshow("MediaPipe Pose Video Prediction", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == 27:  # 按下 ESC 離開
        break

cap.release()
out.release()
pose.close()
cv2.destroyAllWindows()
print(f"處理完成！總共偵測到 {sit_up_count} 次仰臥起坐")
