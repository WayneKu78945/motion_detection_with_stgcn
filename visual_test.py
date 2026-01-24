# COCO 骨架格式關鍵點對應
# 0: 鼻子
# 1: 左眼
# 2: 右眼
# 3: 左耳
# 4: 右耳
# 5: 左肩
# 6: 右肩
# 7: 左肘
# 8: 右肘
# 9: 左手腕
# 10: 右手腕
# 11: 左髖
# 12: 右髖
# 13: 左膝
# 14: 右膝
# 15: 左腳踝
# 16: 右腳踝

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)

import cv2
import numpy as np
from ultralytics import YOLO
import time
import torch
#import joblib

#def SquatDetection(hip_higher_than_knee, hip_lower_than_knee):
#    return hip_higher_than_knee and hip_lower_than_knee

# 設定裝置（優先使用 GPU）
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    torch.backends.cudnn.benchmark = True

pose_model = YOLO("yolo11n-pose.pt")
pose_model.to(device)
# ====== 讀取影片 ======
video_path = r"C:\Users\WayneKu\Desktop\project_2\test1.mp4"  #影片路徑
cap = cv2.VideoCapture(video_path)

# ====== 輸出影片設定 ======
output_path = "done2.avi"
fourcc = cv2.VideoWriter_fourcc(*"XVID")
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

# ====== 骨架連接定義（COCO 格式）======
SKELETON_CONNECTIONS = [
    (5, 7), (7, 9),     # 左臂
    (6, 8), (8, 10),    # 右臂
    (5, 6),             # 雙肩
    (11, 12),           # 雙臀
    (5, 11), (6, 12),   # 軀幹
    (11, 13), (13, 15), # 左腿
    (12, 14), (14, 16)  # 右腿
]

# ====== 選擇最接近畫面中心的人 ======
def get_center_person(results, frame_width, frame_height):
    """從偵測結果中選擇最接近畫面中心的人"""
    if not results or len(results[0].keypoints.xy) == 0:
        return None
    
    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2
    
    all_keypoints = results[0].keypoints.xy
    min_distance = float('inf')
    center_person_idx = 0
    
    for i, kpts in enumerate(all_keypoints):
        kpts_np = kpts.cpu().numpy()
        # 計算該人的中心點（使用髖部中心）
        left_hip = kpts_np[11]
        right_hip = kpts_np[12]
        person_center_x = (left_hip[0] + right_hip[0]) / 2
        person_center_y = (left_hip[1] + right_hip[1]) / 2
        
        # 計算與畫面中心的距離
        distance = np.sqrt((person_center_x - frame_center_x)**2 + (person_center_y - frame_center_y)**2)
        
        if distance < min_distance:
            min_distance = distance
            center_person_idx = i
    
    return all_keypoints[center_person_idx]

# ====== 主迴圈 ======
sit_up_count = 0
state = "up"

# ====== 取得第一幀畫面 ======
ret, first_frame = cap.read()

if not ret:
    print("無法讀取影片")
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    exit()

else:
    results = pose_model.predict(first_frame, conf=0.7, verbose=False, device=device)

    keypoints = get_center_person(results, w, h)
    if keypoints is None:
        print("無法偵測到人體")
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        exit()
        

    keypoints_np = keypoints.cpu().numpy()
    #left_elbow_y = keypoints_np[7][1]  # 數字越小 代表他在影片裡的位置越高
    left_elbow_x = keypoints_np[7][0]  # 數字越小 代表他在影片裡的位置越左
    left_shoulder_y = keypoints_np[5][1]  # 數字越小 代表他在影片裡的位置越高
    left_hips_y = keypoints_np[11][1]  # 數字越小 代表他在影片裡的位置越高
    left_hips_x = keypoints_np[11][0]  # 數字越小 代表他在影片裡的位置越左
    calf_length = abs(keypoints_np[13][1] - keypoints_np[15][1])  # 小腿長度
    shoulder_y_buffer = calf_length / 3  # 小腿長度的三分之一
    left_shoulder_y_with_buffer = left_shoulder_y + shoulder_y_buffer

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = pose_model.predict(frame, conf=0.3, verbose=False, device=device)

    keypoints = get_center_person(results, w, h)
    if keypoints is None:
        out.write(frame)
        continue

    keypoints_np = keypoints.cpu().numpy()

    #left_elbow_y = keypoints_np[7][1]
    left_elbow_x = keypoints_np[7][0]
    left_shoulder_y = keypoints_np[5][1]
    left_hips_y = keypoints_np[11][1]
    left_hips_x = keypoints_np[11][0]
    left_shoulder_y_with_buffer = left_shoulder_y + shoulder_y_buffer

    # 數字越小 代表他在影片裡的位置越高
    #elbow_with_buffer = left_elbow_y + elbow_buffer
    #buffer_down = left_shoulder_y - shoulder_y_buffer
    #buffer_up   = left_shoulder_y + shoulder_y_buffer
    if left_elbow_x >= left_hips_x:  # 往上動作
        if state == "up":
            state = "down"

    if left_shoulder_y_with_buffer > left_hips_y:   # 往下動作
       if state == "down":
            sit_up_count += 1
            state = "up"
  
    #cv2.putText(frame, status, (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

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
    cv2.imshow("YOLO Pose Video Prediction", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == 27:  # 按下 ESC 離開
        break

cap.release()
out.release()
cv2.destroyAllWindows()
