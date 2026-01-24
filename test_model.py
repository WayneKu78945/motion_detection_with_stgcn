"""
單一影片測試腳本
- 使用與 test_all_video2.py 相同的預處理方法
- One Euro Filter (速度自適應平滑) + Conf Gating
- PreNormalize2D (與訓練時相同的正規化)
"""

import os
import cv2
import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Patch torch.load for compatibility
_old_torch_load = torch.load
def _torch_load_patch(*args, **kwargs):
    try:
        kwargs.setdefault("weights_only", False)
    except Exception:
        pass
    return _old_torch_load(*args, **kwargs)
torch.load = _torch_load_patch

from ultralytics import YOLO
from mmaction.apis import init_recognizer, inference_recognizer


# ====== 設定 ======
CFG_PATH = r"C:\Users\WayneKu\Desktop\project_2\mmaction2\configs\skeleton\stgcnpp\mystgcnpp_j+jm.py"
CKPT_PATH = r"C:\Users\WayneKu\Desktop\project_2\stgcnpp_joint_joint_motion.pth"
VIDEO_PATH = r"C:\Users\WayneKu\Desktop\project_2\test.mkv"
POSE_MODEL_PATH = "yolo26x-pose.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 固定幀數設定
TARGET_FRAMES = 300  # 每支影片固定取 300 frames

# One Euro Filter 設定
ONE_EURO_MIN_CUTOFF = 1.4
ONE_EURO_BETA = 0.04
ONE_EURO_D_CUTOFF = 1.0
CONF_GATING_THRESHOLD = 0.3
CONFIDENCE_THRESHOLD = 0.5

# 是否啟用各項處理
ENABLE_ONE_EURO_FILTER = True
ENABLE_ROOT_CENTER_NORMALIZE = True
ENABLE_PRE_NORMALIZE_2D = True  # 重要：與訓練時相同的正規化

# 無效關節點 (臉部點對於 squat 不重要)
INVALID_KEYPOINTS = [0, 1, 2, 3, 4]


# ====== One Euro Filter (速度自適應平滑) + Conf Gating ======
class OneEuroFilter:
    """
    One Euro Filter - 速度自適應低通濾波器
    
    特點:
    - 靜止時: 高度平滑，減少抖動
    - 快速移動時: 降低平滑，減少延遲
    
    支援 Conf Gating: 置信度低的關節點不更新，沿用上一幀值
    """
    def __init__(self, min_cutoff=1.4, beta=0.04, d_cutoff=1.0, 
                 num_keypoints=17, conf_threshold=0.3):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.num_keypoints = num_keypoints
        self.conf_threshold = conf_threshold
        
        self.x_prev = None
        self.dx_prev = None
        self.initialized = False
        self.update_mask = None
        
    def _smoothing_factor(self, t_e, cutoff):
        r = 2 * np.pi * cutoff * t_e
        return r / (r + 1)
    
    def _exponential_smoothing(self, alpha, x, x_prev):
        return alpha * x + (1 - alpha) * x_prev
    
    def update(self, keypoints, conf_scores=None, dt=1/30):
        keypoints = keypoints.astype(np.float32)
        t_e = dt
        
        if not self.initialized:
            self.x_prev = keypoints.copy()
            self.dx_prev = np.zeros_like(keypoints)
            self.initialized = True
            self.update_mask = np.ones(self.num_keypoints, dtype=bool)
            return self.x_prev
        
        if conf_scores is not None:
            self.update_mask = conf_scores >= self.conf_threshold
        else:
            self.update_mask = np.ones(self.num_keypoints, dtype=bool)
        
        for i in range(self.num_keypoints):
            if not self.update_mask[i]:
                continue
            
            dx = (keypoints[i] - self.x_prev[i]) / t_e
            alpha_d = self._smoothing_factor(t_e, self.d_cutoff)
            dx_hat = self._exponential_smoothing(alpha_d, dx, self.dx_prev[i])
            
            speed = np.linalg.norm(dx_hat)
            cutoff = self.min_cutoff + self.beta * speed
            alpha = self._smoothing_factor(t_e, cutoff)
            
            x_hat = self._exponential_smoothing(alpha, keypoints[i], self.x_prev[i])
            
            self.x_prev[i] = x_hat
            self.dx_prev[i] = dx_hat
        
        return self.x_prev.copy()
    
    def reset(self):
        self.x_prev = None
        self.dx_prev = None
        self.initialized = False
        self.update_mask = None


# ====== PreNormalize2D (與訓練時相同的正規化) ======
def pre_normalize_2d(keypoints, img_shape):
    """
    與 mmaction2 的 PreNormalize2D 相同的正規化
    將像素座標正規化到 [-0.5, 0.5] 範圍
    """
    h, w = img_shape
    keypoints = keypoints.astype(np.float32).copy()
    
    # 除以影像尺寸，再減 0.5
    keypoints[..., 0] = keypoints[..., 0] / w - 0.5  # x
    keypoints[..., 1] = keypoints[..., 1] / h - 0.5  # y
    
    return keypoints


# ====== Root-Center + Normalize (使用骨架尺度) ======
def root_center_normalize(keypoints, img_shape):
    """
    將關鍵點進行 root-center 和 normalize 處理 (使用骨架尺度)
    """
    h, w = img_shape
    keypoints = keypoints.astype(np.float32).copy()
    
    # 計算 root center (髖部中心)
    left_hip = keypoints[11]
    right_hip = keypoints[12]
    root_center = (left_hip + right_hip) / 2
    
    # 計算骨架尺度 (軀幹長度)
    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]
    shoulder_center = (left_shoulder + right_shoulder) / 2
    torso_length = np.linalg.norm(shoulder_center - root_center)
    
    # 避免除以零
    skeleton_scale = max(torso_length, 1.0)
    
    # 以 root center 為原點進行平移
    keypoints_centered = keypoints - root_center
    
    # 使用骨架尺度進行正規化
    keypoints_centered = keypoints_centered / skeleton_scale
    
    return keypoints_centered, skeleton_scale


def uniform_sample_frames(keypoints, scores, target_frames):
    """
    將 keypoints 和 scores 均勻採樣或填充到目標幀數
    
    Args:
        keypoints: np.array, shape (T, V, C)
        scores: np.array, shape (T, V)
        target_frames: int, 目標幀數
    
    Returns:
        keypoints: np.array, shape (target_frames, V, C)
        scores: np.array, shape (target_frames, V)
    """
    T = len(keypoints)
    
    if T == target_frames:
        return keypoints, scores
    elif T > target_frames:
        # 均勻採樣
        indices = np.linspace(0, T - 1, target_frames, dtype=int)
        return keypoints[indices], scores[indices]
    else:
        # 填充 (重複最後一幀)
        pad_length = target_frames - T
        keypoints_padded = np.concatenate([
            keypoints,
            np.tile(keypoints[-1:], (pad_length, 1, 1))
        ], axis=0)
        scores_padded = np.concatenate([
            scores,
            np.tile(scores[-1:], (pad_length, 1))
        ], axis=0)
        return keypoints_padded, scores_padded


def score_to_label(score):
    """將 clinical TS 分數轉換為類別標籤"""
    if score <= 30:
        return 0   # low
    elif score < 42:
        return 1   # mid
    else:
        return 2   # high


def label_to_name(label):
    """將類別標籤轉換為名稱"""
    names = ['low', 'mid', 'high']
    if isinstance(label, int) and 0 <= label < len(names):
        return names[label]
    return 'uncertain'


def get_center_person(results, frame_width, frame_height):
    """從偵測結果中選擇最接近畫面中心的人"""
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
        left_hip = kpts_np[11]
        right_hip = kpts_np[12]
        person_center_x = (left_hip[0] + right_hip[0]) / 2
        person_center_y = (left_hip[1] + right_hip[1]) / 2
        
        distance = np.sqrt((person_center_x - frame_center_x)**2 + 
                          (person_center_y - frame_center_y)**2)
        
        if distance < min_distance:
            min_distance = distance
            center_person_idx = i
    
    keypoints = all_keypoints[center_person_idx].cpu().numpy()
    conf = all_confs[center_person_idx].cpu().numpy() if all_confs is not None else np.ones(17)
    
    return keypoints, conf


def process_video_for_inference(video_path, pose_model, device):
    """
    處理單一影片，提取骨架資料 (與 test_all_video2.py 相同的處理方式)
    
    Returns:
        keypoint: np.array, shape (1, T, V, C)
        keypoint_score: np.array, shape (1, T, V)
        img_shape: tuple (H, W)
        total_frames: int
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片: {video_path}")
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    dt = 1.0 / fps
    
    # 初始化 One Euro Filter
    one_euro_filter = None
    if ENABLE_ONE_EURO_FILTER:
        one_euro_filter = OneEuroFilter(
            min_cutoff=ONE_EURO_MIN_CUTOFF,
            beta=ONE_EURO_BETA,
            d_cutoff=ONE_EURO_D_CUTOFF,
            num_keypoints=17,
            conf_threshold=CONF_GATING_THRESHOLD
        )
    
    all_keypoints = []
    all_scores = []
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        results = pose_model.predict(
            frame, 
            conf=CONFIDENCE_THRESHOLD, 
            verbose=False, 
            device=device
        )
        
        keypoints, scores = get_center_person(results, w, h)
        
        if keypoints is None:
            keypoints = np.zeros((17, 2), dtype=np.float32)
            scores = np.zeros(17, dtype=np.float32)
        
        # 將無效關節點 (臉部) 的置信度設為 0
        for invalid_idx in INVALID_KEYPOINTS:
            scores[invalid_idx] = 0.0
        
        # One Euro Filter (速度自適應平滑) + Conf Gating
        # 注意：要在 PreNormalize2D 之前做，因為濾波器需要原始像素座標
        if one_euro_filter is not None:
            keypoints = one_euro_filter.update(keypoints, conf_scores=scores, dt=dt)
        
        # PreNormalize2D (與訓練時相同的正規化) - 重要！
        if ENABLE_PRE_NORMALIZE_2D:
            keypoints = pre_normalize_2d(keypoints, (h, w))
        
        # Root-Center + Skeleton-Scale Normalize (如果同時啟用 PreNormalize2D，這個通常不需要)
        if ENABLE_ROOT_CENTER_NORMALIZE:
            keypoints, _ = root_center_normalize(keypoints, (h, w))
        
        all_keypoints.append(keypoints)
        all_scores.append(scores)
    
    cap.release()
    
    if len(all_keypoints) == 0:
        raise RuntimeError("影片沒有幀！")
    
    print(f"[INFO] 讀取 {frame_count} 幀")
    
    keypoints_array = np.array(all_keypoints, dtype=np.float32)  # (T, V, C)
    scores_array = np.array(all_scores, dtype=np.float32)        # (T, V)
    
    original_frames = len(all_keypoints)
    
    # 固定取 TARGET_FRAMES 幀
    if TARGET_FRAMES is not None:
        keypoints_array, scores_array = uniform_sample_frames(
            keypoints_array, scores_array, TARGET_FRAMES
        )
        print(f"[INFO] 採樣/填充: {original_frames} -> {TARGET_FRAMES} 幀")
    
    # 轉換為 (M, T, V, C) 格式
    keypoints_array = keypoints_array[np.newaxis, ...]  # (1, T, V, C)
    scores_array = scores_array[np.newaxis, ...]        # (1, T, V)
    
    # 返回實際的幀數 (採樣後的)，確保與 keypoint shape 一致
    actual_frames = keypoints_array.shape[1]
    
    return keypoints_array, scores_array, (h, w), actual_frames


def main():
    print("=" * 60)
    print("單一影片測試工具")
    print("=" * 60)
    
    assert os.path.exists(CFG_PATH), f"Missing config: {CFG_PATH}"
    assert os.path.exists(CKPT_PATH), f"Missing checkpoint: {CKPT_PATH}"
    assert os.path.exists(VIDEO_PATH), f"Missing video: {VIDEO_PATH}"
    
    # 設定裝置
    device = DEVICE
    print(f"使用裝置: {device}")
    
    # 顯示啟用的功能
    print(f"\n啟用的前處理功能:")
    if ENABLE_ONE_EURO_FILTER:
        print(f"  ✓ One Euro Filter (速度自適應平滑)")
        print(f"    - min_cutoff: {ONE_EURO_MIN_CUTOFF}")
        print(f"    - beta: {ONE_EURO_BETA}")
        print(f"  ✓ Conf Gating (置信度閾值: {CONF_GATING_THRESHOLD})")
    else:
        print(f"  ✗ One Euro Filter (已停用)")
    
    if ENABLE_ROOT_CENTER_NORMALIZE:
        print(f"  ✓ Root-Center + Skeleton-Scale Normalize")
    else:
        print(f"  ✗ Root-Center Normalize (已停用)")
    
    if ENABLE_PRE_NORMALIZE_2D:
        print(f"  ✓ PreNormalize2D (與訓練時相同的正規化)")
    else:
        print(f"  ✗ PreNormalize2D (已停用) ⚠️ 注意：這可能導致推理結果異常")
    
    # 載入模型
    print(f"\n載入姿態估計模型: {POSE_MODEL_PATH}")
    pose_model = YOLO(POSE_MODEL_PATH)
    pose_model.to(device)
    
    print(f"載入動作辨識模型: {CKPT_PATH}")
    recognizer = init_recognizer(CFG_PATH, CKPT_PATH, device=device)
    
    # 處理影片
    print(f"\n處理影片: {VIDEO_PATH}")
    keypoint, keypoint_score, img_shape, total_frames = process_video_for_inference(
        VIDEO_PATH, pose_model, device
    )
    
    print(f"[INFO] keypoint shape = {keypoint.shape} (M,T,V,C)")
    print(f"[INFO] keypoint_score shape = {keypoint_score.shape} (M,T,V)")
    print(f"[INFO] total_frames = {total_frames}, img_shape = {img_shape}")
    
    # 建立 data dict
    data = dict(
        keypoint=keypoint,
        keypoint_score=keypoint_score,
        img_shape=img_shape,
        total_frames=total_frames,
        label=-1
    )
    
    # 推理
    result = inference_recognizer(recognizer, data)
    
    # 取得 scores
    if hasattr(result, "pred_score"):
        scores = result.pred_score
    elif hasattr(result, "pred_scores"):
        scores = result.pred_scores
    else:
        raise AttributeError("Result has no pred_score(s).")
    
    scores = scores.cpu()
    p = scores.numpy()
    
    # 計算期望 TS 分數
    CLASS_TO_TS = np.array([30, 42, 50], dtype=np.float32)
    ts_score = float((p * CLASS_TO_TS).sum())
    
    # 信心判斷
    p_sorted = np.sort(p)[::-1]
    confidence_ok = (p_sorted[0] >= 0.6) or (p_sorted[0] - p_sorted[1] >= 0.2)
    
    if confidence_ok:
        predicted_label = score_to_label(ts_score)
    else:
        predicted_label = int(np.argmax(p))  # 使用最高機率的類別
    
    # topk
    topk = min(3, scores.numel())
    top_scores, top_inds = scores.topk(topk)
    
    # 輸出結果
    print("\n" + "=" * 60)
    print("推理結果")
    print("=" * 60)
    print(f"TS score (expected) = {ts_score:.2f}")
    print(f"Final label: {label_to_name(predicted_label)}")
    print(f"Confidence OK: {confidence_ok}")
    
    print("\n各類別機率:")
    print(f"  low (<=30):  {p[0]:.4f}")
    print(f"  mid (30-42): {p[1]:.4f}")
    print(f"  high (>=42): {p[2]:.4f}")
    
    print("\nTop-3 predictions:")
    for i in range(topk):
        label_idx = int(top_inds[i])
        prob = float(top_scores[i])
        print(f"  {label_to_name(label_idx)}: {prob:.4f}")


if __name__ == "__main__":
    main()
