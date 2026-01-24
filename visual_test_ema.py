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

# ====== One Euro Filter (速度自適應平滑) + Conf Gating ======
class OneEuroFilter:
    """
    One Euro Filter - 速度自適應低通濾波器
    
    特點:
    - 靜止時: 高度平滑，減少抖動
    - 快速移動時: 降低平滑，減少延遲
    
    支援 Conf Gating: 置信度低的關節點不更新，沿用上一幀值
    
    參考論文: "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems"
    """
    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0, 
                 num_keypoints=17, conf_threshold=0.3):
        """
        初始化 One Euro Filter
        
        Args:
            min_cutoff: 最小截止頻率 (Hz)，控制靜止時的平滑程度，值越小越平滑
            beta: 速度係數，控制速度對截止頻率的影響，值越大對快速移動越靈敏
            d_cutoff: 導數濾波器的截止頻率
            num_keypoints: 關鍵點數量 (COCO 格式為 17)
            conf_threshold: 置信度閾值，低於此值的關節點不更新
        """
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.num_keypoints = num_keypoints
        self.conf_threshold = conf_threshold
        
        # 每個關鍵點的狀態
        self.x_prev = None           # 上一幀的平滑座標
        self.dx_prev = None          # 上一幀的速度 (導數)
        self.initialized = False
        self.update_mask = None
        self.current_alpha = None    # 記錄每個關節的當前 alpha 值 (用於顯示)
        
    def _smoothing_factor(self, t_e, cutoff):
        """計算平滑因子 alpha"""
        r = 2 * np.pi * cutoff * t_e
        return r / (r + 1)
    
    def _exponential_smoothing(self, alpha, x, x_prev):
        """指數平滑"""
        return alpha * x + (1 - alpha) * x_prev
    
    def update(self, keypoints, conf_scores=None, dt=1/30):
        """
        更新 One Euro Filter (支援 Conf Gating)
        
        Args:
            keypoints: 當前幀的關鍵點座標 (numpy array, shape: [17, 2])
            conf_scores: 關鍵點置信度 (numpy array, shape: [17,])，可選
            dt: 時間間隔 (秒)，預設 1/30 秒 (30fps)
        
        Returns:
            平滑後的關鍵點座標
        """
        keypoints = keypoints.astype(np.float32)
        t_e = dt  # 時間間隔
        
        if not self.initialized:
            self.x_prev = keypoints.copy()
            self.dx_prev = np.zeros_like(keypoints)
            self.initialized = True
            self.update_mask = np.ones(self.num_keypoints, dtype=bool)
            self.current_alpha = np.ones(self.num_keypoints) * 0.5
            return self.x_prev
        
        # 建立更新遮罩
        if conf_scores is not None:
            self.update_mask = conf_scores >= self.conf_threshold
        else:
            self.update_mask = np.ones(self.num_keypoints, dtype=bool)
        
        # 初始化當前幀的 alpha 記錄
        self.current_alpha = np.zeros(self.num_keypoints)
        
        # 對每個關節點分別處理
        for i in range(self.num_keypoints):
            if not self.update_mask[i]:
                # Conf Gating: 置信度低，不更新，沿用上一幀
                self.current_alpha[i] = 0.0  # 標記為未更新
                continue
            
            # === One Euro Filter 核心演算法 ===
            
            # 1. 計算導數 (速度)
            dx = (keypoints[i] - self.x_prev[i]) / t_e
            
            # 2. 平滑導數
            alpha_d = self._smoothing_factor(t_e, self.d_cutoff)
            dx_hat = self._exponential_smoothing(alpha_d, dx, self.dx_prev[i])
            
            # 3. 根據速度計算自適應截止頻率
            speed = np.linalg.norm(dx_hat)  # 速度大小
            cutoff = self.min_cutoff + self.beta * speed
            
            # 4. 計算自適應 alpha
            alpha = self._smoothing_factor(t_e, cutoff)
            self.current_alpha[i] = alpha
            
            # 5. 平滑座標
            x_hat = self._exponential_smoothing(alpha, keypoints[i], self.x_prev[i])
            
            # 更新狀態
            self.x_prev[i] = x_hat
            self.dx_prev[i] = dx_hat
        
        return self.x_prev.copy()
    
    def get_update_mask(self):
        """取得上一次更新的遮罩 (哪些關節點被更新了)"""
        return self.update_mask if self.update_mask is not None else np.ones(self.num_keypoints, dtype=bool)
    
    def get_current_alpha(self):
        """取得當前每個關節點的 alpha 值 (用於顯示)"""
        return self.current_alpha if self.current_alpha is not None else np.ones(self.num_keypoints) * 0.5
    
    def get_avg_alpha(self):
        """取得有更新的關節點的平均 alpha 值"""
        if self.current_alpha is None or self.update_mask is None:
            return 0.5
        updated_alphas = self.current_alpha[self.update_mask]
        return np.mean(updated_alphas) if len(updated_alphas) > 0 else 0.5
    
    def reset(self):
        """重置濾波器狀態"""
        self.x_prev = None
        self.dx_prev = None
        self.initialized = False
        self.update_mask = None
        self.current_alpha = None


# 為了向後相容，保留 EMAFilter 別名
EMAFilter = OneEuroFilter

# ====== Root-Center + Normalize (使用骨架尺度) ======
def root_center_normalize(keypoints, img_shape):
    """
    將關鍵點進行 root-center 和 normalize 處理 (使用骨架尺度)
    
    Args:
        keypoints: 關鍵點座標 (numpy array, shape: [17, 2])，應為 EMA 平滑後的結果
        img_shape: 圖片尺寸 (h, w)，用於備用
    
    Returns:
        normalized_keypoints: 正規化後的關鍵點座標
        root_center: 根節點中心座標 (髖部中心)
        skeleton_scale: 骨架尺度 (軀幹長度)
    """
    h, w = img_shape
    keypoints = keypoints.astype(np.float32).copy()
    
    # 計算 root center (髖部中心，關節點 11 和 12 的中點)
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    root_center = (left_hip + right_hip) / 2
    
    # 計算骨架尺度 (軀幹長度: 肩膀中心到髖部中心的距離)
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    shoulder_center = (left_shoulder + right_shoulder) / 2
    
    # 軀幹長度 = 肩膀中心到髖部中心的歐氏距離
    torso_length = np.linalg.norm(shoulder_center - root_center)
    
    # 避免除以零，設定最小尺度
    skeleton_scale = max(torso_length, 1.0)
    
    # 以 root center 為原點進行平移
    keypoints_centered = keypoints - root_center
    
    # 使用骨架尺度進行正規化 (而非圖片尺寸)
    keypoints_centered = keypoints_centered / skeleton_scale
    
    return keypoints_centered, root_center, skeleton_scale


# 設定裝置（優先使用 GPU）
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    torch.backends.cudnn.benchmark = True

pose_model = YOLO("yolo26x-pose.pt")
pose_model.to(device)

# ====== 讀取影片 ======
video_path = r"C:\Users\WayneKu\Desktop\project_2\test.mkv"  #影片路徑
cap = cv2.VideoCapture(video_path)

# ====== 輸出影片設定 ======
output_path = r"C:\Users\WayneKu\Desktop\project_2\done_ema.avi"
fourcc = cv2.VideoWriter_fourcc(*"XVID")
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_path, fourcc, int(fps), (w, h))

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

# ====== 初始化 One Euro Filter (速度自適應濾波器) ======
# min_cutoff: 越小越平滑（靜止時）
# beta: 越大對快速移動越靈敏
# conf_threshold: 置信度低於此值的關節點不更新
one_euro_filter = OneEuroFilter(
    min_cutoff=1.0,      # 靈敏度（越小越平滑）
    beta=0.04,          # 速度係數（越大對快速移動越靈敏）
    d_cutoff=1.0,        # 導數濾波器截止頻率
    num_keypoints=17,
    conf_threshold=0.3   # Conf Gating 閾值
)

# ====== 無效關節點 (臉部點對於 squat 不重要) ======
# 0: 鼻子, 1: 左眼, 2: 右眼, 3: 左耳, 4: 右耳
INVALID_KEYPOINTS = [0, 1, 2, 3, 4]

# ====== 選擇最接近畫面中心的人 ======
def get_center_person(results, frame_width, frame_height):
    """從偵測結果中選擇最接近畫面中心的人，並返回關鍵點和置信度"""
    if not results or len(results[0].keypoints.xy) == 0:
        return None, None
    
    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2
    
    all_keypoints = results[0].keypoints.xy
    all_confs = results[0].keypoints.conf if results[0].keypoints.conf is not None else None
    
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
    
    keypoints = all_keypoints[center_person_idx]
    conf = all_confs[center_person_idx] if all_confs is not None else None
    
    return keypoints, conf

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = pose_model.predict(frame, conf=0.5, verbose=False, device=device)  #  再考慮要0.3 0.5 還是0.7

    keypoints, conf_scores = get_center_person(results, w, h)
    if keypoints is None:
        out.write(frame)
        continue

    keypoints_np = keypoints.cpu().numpy()
    conf_np = conf_scores.cpu().numpy() if conf_scores is not None else np.ones(17)
    
    # === 將無效關節點 (臉部) 的置信度設為 0 ===
    # 只設 score=0，不動座標，避免污染 OneEuro Filter
    for invalid_idx in INVALID_KEYPOINTS:
        conf_np[invalid_idx] = 0.0
    
    # 使用 One Euro Filter 平滑關鍵點 (速度自適應 + Conf Gating)
    dt = 1.0 / fps if fps > 0 else 1/30  # 使用實際 fps 計算時間間隔
    keypoints_smoothed = one_euro_filter.update(keypoints_np, conf_scores=conf_np, dt=dt)
    update_mask = one_euro_filter.get_update_mask()  # 取得哪些關節點被更新了
    avg_alpha = one_euro_filter.get_avg_alpha()      # 取得平均 alpha (反映當前運動速度)
    
    # 使用 root-center + normalize (骨架尺度) 處理平滑後的結果 (用於後續模型輸入)
    keypoints_normalized, root_center, skeleton_scale = root_center_normalize(keypoints_smoothed, (h, w))
    
    # 計算統計資訊
    avg_conf = np.mean(conf_np)
    low_conf_count = np.sum(conf_np < one_euro_filter.conf_threshold)
    updated_count = np.sum(update_mask)

    # 顯示資訊 (加入 One Euro Filter、Conf Gating、Root-Center Normalize 標示)
    cv2.putText(frame, f"[One Euro Filter] min_cutoff={one_euro_filter.min_cutoff}, beta={one_euro_filter.beta}", (10, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(frame, f"[Adaptive Alpha] avg_alpha={avg_alpha:.3f} (0=slow, 1=fast)", (10, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(frame, f"[Conf Gating] th={one_euro_filter.conf_threshold} | Updated: {updated_count}/17", (10, 720), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(frame, f"[Root-Center + Skeleton-Scale Normalize] scale={skeleton_scale:.1f}px", (10, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Root Center: ({root_center[0]:.1f}, {root_center[1]:.1f})", (10, 800), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    # 顯示正規化後的座標 (範例：鼻子、左髖、右髖)
    nose_status = "upd" if update_mask[0] else "skip"
    lhip_status = "upd" if update_mask[11] else "skip"
    rhip_status = "upd" if update_mask[12] else "skip"
    cv2.putText(frame, f"Nose(norm): ({keypoints_normalized[0][0]:.3f}, {keypoints_normalized[0][1]:.3f}) conf={conf_np[0]:.2f} [{nose_status}]", (10, 840), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)
    cv2.putText(frame, f"L_Hip(norm): ({keypoints_normalized[11][0]:.3f}, {keypoints_normalized[11][1]:.3f}) conf={conf_np[11]:.2f} [{lhip_status}]", (10, 870), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)
    cv2.putText(frame, f"R_Hip(norm): ({keypoints_normalized[12][0]:.3f}, {keypoints_normalized[12][1]:.3f}) conf={conf_np[12]:.2f} [{rhip_status}]", (10, 900), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 2)

    # === 畫 Root Center 標記 ===
    root_x, root_y = int(root_center[0]), int(root_center[1])
    cv2.circle(frame, (root_x, root_y), 8, (255, 0, 0), -1)  # 藍色大圓點標記 root center
    cv2.circle(frame, (root_x, root_y), 12, (255, 0, 0), 2)  # 藍色外圈

    # === 畫關節點 (使用 One Euro Filter 平滑後的座標，顏色根據是否被更新 + alpha 值) ===
    current_alphas = one_euro_filter.get_current_alpha()
    for i, (x, y) in enumerate(keypoints_smoothed.astype(int)):
        conf = conf_np[i]
        was_updated = update_mask[i]
        
        if was_updated:
            # 有更新：根據置信度顯示顏色
            if conf >= 0.7:
                color = (0, 255, 0)    # 高置信度：綠色
            else:
                color = (0, 255, 255)  # 中置信度：黃色
        else:
            # 被跳過 (沿用上一幀)：紅色 + 外框
            color = (0, 0, 255)    # 低置信度/被跳過：紅色
        
        # 圓點大小也根據置信度調整
        radius = int(3 + conf * 4)  # 置信度越高，圓點越大
        cv2.circle(frame, (x, y), radius, color, -1)
        
        # 被跳過的關節點加外框標示
        if not was_updated:
            cv2.circle(frame, (x, y), radius + 3, (0, 0, 255), 2)  # 紅色外框
            cv2.putText(frame, f"{conf:.2f}", (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    # === 畫原始關節點 (用於對比，小灰點) ===
    for (x, y) in keypoints_np.astype(int):
        cv2.circle(frame, (x, y), 2, (128, 128, 128), -1)  # 灰色小圓點 (原始值)

    # === 畫骨架線 (使用 One Euro Filter 平滑後的座標) ===
    for start_idx, end_idx in SKELETON_CONNECTIONS:
        x1, y1 = keypoints_smoothed[start_idx].astype(int)
        x2, y2 = keypoints_smoothed[end_idx].astype(int)
        cv2.line(frame, (x1, y1), (x2, y2), (100, 255, 255), 2)  # 淺黃線

    # 顯示與輸出
    cv2.imshow("YOLO Pose Video Prediction (One Euro Filter)", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == 27:  # 按下 ESC 離開
        break

cap.release()
out.release()
cv2.destroyAllWindows()
