"""
測試所有影片的推理腳本
- 使用與 output_pkl.py 相同的預處理方法
- 批次處理所有測試影片
- 輸出結果到 CSV 檔案
"""

import os
import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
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


# ====== 設定 ======
class Config:
    # 模型設定
    POSE_MODEL_PATH = "yolo26x-pose.pt"
    CONFIDENCE_THRESHOLD = 0.5
    
    # mmaction2 模型設定 (STGCN)
    CFG_PATH = r"C:\Users\WayneKu\Desktop\project_2\mmaction2\configs\skeleton\stgcnpp\mystgcnpp_j+jm.py"
    CKPT_PATH = r"C:\Users\WayneKu\Desktop\project_2\stgcnpp_joint_joint_motion.pth"
    
    # 資料集路徑
    VIDEO_ROOT = r"C:\Users\WayneKu\Desktop\project_2\video"
    LABEL_ROOT = r"C:\Users\WayneKu\Desktop\project_2\label"
    OUTPUT_CSV_PATH = r"C:\Users\WayneKu\Desktop\project_2\inference_results2.csv"
    
    # 固定幀數設定
    TARGET_FRAMES = 300  # 每支影片固定取 300 frames
    
    # 是否使用 GPU
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # One Euro Filter 設定
    ONE_EURO_MIN_CUTOFF = 1.4
    ONE_EURO_BETA = 0.04
    ONE_EURO_D_CUTOFF = 1.0
    CONF_GATING_THRESHOLD = 0.3
    
    # 是否啟用各項處理
    ENABLE_ONE_EURO_FILTER = True
    ENABLE_ROOT_CENTER_NORMALIZE = False  #  「PreNormalize2D 裡面通常會包含 root-center
    ENABLE_PRE_NORMALIZE_2D = True  # 重要：與訓練時相同的正規化
    
    # 無效關節點 (臉部點對於 squat 不重要)
    INVALID_KEYPOINTS = [0, 1, 2, 3, 4]
    
    # 測試用：限制處理的影片數量 (設為 None 表示處理全部)
    MAX_VIDEOS = None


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


def get_label_from_excel(label_root, category, subject_id, exercise_num):
    """從 Excel 檔案讀取 clinical TS 分數"""
    excel_path = Path(label_root) / category / subject_id / f"Es{exercise_num}" / "Label" / f"ClinicalAssessment_{subject_id}.xlsx"
    
    if not excel_path.exists():
        return None
    
    try:
        df = pd.read_excel(excel_path)
        column_name = f"clinical TS Ex#{exercise_num}"
        
        if column_name in df.columns:
            score = df[column_name].iloc[0]
            return float(score) if pd.notna(score) else None
        else:
            return None
    except Exception as e:
        print(f"讀取 Excel 錯誤: {e}")
        return None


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
    處理單一影片，提取骨架資料 (與 output_pkl.py 相同的處理方式)
    
    Returns:
        keypoint: np.array, shape (1, T, V, C)
        keypoint_score: np.array, shape (1, T, V)
        img_shape: tuple (H, W)
        total_frames: int
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"無法開啟影片: {video_path}")
        return None, None, None, 0
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    dt = 1.0 / fps
    
    # 初始化 One Euro Filter
    one_euro_filter = None
    if Config.ENABLE_ONE_EURO_FILTER:
        one_euro_filter = OneEuroFilter(
            min_cutoff=Config.ONE_EURO_MIN_CUTOFF,
            beta=Config.ONE_EURO_BETA,
            d_cutoff=Config.ONE_EURO_D_CUTOFF,
            num_keypoints=17,
            conf_threshold=Config.CONF_GATING_THRESHOLD
        )
    
    all_keypoints = []
    all_scores = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        results = pose_model.predict(
            frame, 
            conf=Config.CONFIDENCE_THRESHOLD, 
            verbose=False, 
            device=device
        )
        
        keypoints, scores = get_center_person(results, w, h)
        
        if keypoints is None:
            keypoints = np.zeros((17, 2), dtype=np.float32)
            scores = np.zeros(17, dtype=np.float32)
        
        # 將無效關節點 (臉部) 的置信度設為 0
        for invalid_idx in Config.INVALID_KEYPOINTS:
            scores[invalid_idx] = 0.0
        
        # One Euro Filter (速度自適應平滑) + Conf Gating
        # 注意：要在 PreNormalize2D 之前做，因為濾波器需要原始像素座標
        if one_euro_filter is not None:
            keypoints = one_euro_filter.update(keypoints, conf_scores=scores, dt=dt)
        
        # PreNormalize2D (與訓練時相同的正規化) - 重要！
        if Config.ENABLE_PRE_NORMALIZE_2D:
            keypoints = pre_normalize_2d(keypoints, (h, w))
        
        # Root-Center + Skeleton-Scale Normalize (如果同時啟用 PreNormalize2D，這個通常不需要)
        if Config.ENABLE_ROOT_CENTER_NORMALIZE:
            keypoints, _ = root_center_normalize(keypoints, (h, w))
        
        all_keypoints.append(keypoints)
        all_scores.append(scores)
    
    cap.release()
    
    if len(all_keypoints) == 0:
        return None, None, None, 0
    
    keypoints_array = np.array(all_keypoints, dtype=np.float32)  # (T, V, C)
    scores_array = np.array(all_scores, dtype=np.float32)        # (T, V)
    
    original_frames = len(all_keypoints)
    
    # 固定取 TARGET_FRAMES 幀
    if Config.TARGET_FRAMES is not None:
        keypoints_array, scores_array = uniform_sample_frames(
            keypoints_array, scores_array, Config.TARGET_FRAMES
        )
    
    # 轉換為 (M, T, V, C) 格式
    keypoints_array = keypoints_array[np.newaxis, ...]  # (1, T, V, C)
    scores_array = scores_array[np.newaxis, ...]        # (1, T, V)
    
    # 返回實際的幀數 (採樣後的)，確保與 keypoint shape 一致
    actual_frames = keypoints_array.shape[1]
    
    return keypoints_array, scores_array, (h, w), actual_frames


def find_all_videos(root_path, label_root):
    """遍歷資料夾找出所有影片"""
    video_list = []
    root = Path(root_path)
    
    # 處理 CG 資料夾
    cg_path = root / "CG"
    if cg_path.exists():
        # Expert
        expert_path = cg_path / "Expert"
        if expert_path.exists():
            for subject_dir in expert_path.iterdir():
                if subject_dir.is_dir():
                    subject_id = subject_dir.name
                    for exercise_dir in subject_dir.iterdir():
                        if exercise_dir.is_dir() and exercise_dir.name.startswith("Es"):
                            exercise_num = int(exercise_dir.name[2:])
                            score = get_label_from_excel(label_root, "CG/Expert", subject_id, exercise_num)
                            for video_file in exercise_dir.rglob("*.mp4"):
                                video_list.append({
                                    'path': str(video_file),
                                    'name': video_file.stem,
                                    'category': 'CG/Expert',
                                    'subject_id': subject_id,
                                    'exercise_num': exercise_num,
                                    'ground_truth_score': score,
                                    'ground_truth_label': score_to_label(score) if score is not None else None
                                })
        
        # NotExpert
        not_expert_path = cg_path / "NotExpert"
        if not_expert_path.exists():
            for subject_dir in not_expert_path.iterdir():
                if subject_dir.is_dir():
                    subject_id = subject_dir.name
                    for exercise_dir in subject_dir.iterdir():
                        if exercise_dir.is_dir() and exercise_dir.name.startswith("Es"):
                            exercise_num = int(exercise_dir.name[2:])
                            score = get_label_from_excel(label_root, "CG/NotExpert", subject_id, exercise_num)
                            for video_file in exercise_dir.rglob("*.mp4"):
                                video_list.append({
                                    'path': str(video_file),
                                    'name': video_file.stem,
                                    'category': 'CG/NotExpert',
                                    'subject_id': subject_id,
                                    'exercise_num': exercise_num,
                                    'ground_truth_score': score,
                                    'ground_truth_label': score_to_label(score) if score is not None else None
                                })
    
    # 處理 GPP 資料夾
    gpp_path = root / "GPP"
    if gpp_path.exists():
        for category in ['BackPain', 'Parkinson', 'Stroke']:
            category_path = gpp_path / category
            if category_path.exists():
                for subject_dir in category_path.iterdir():
                    if subject_dir.is_dir():
                        subject_id = subject_dir.name
                        for exercise_dir in subject_dir.iterdir():
                            if exercise_dir.is_dir() and exercise_dir.name.startswith("Es"):
                                exercise_num = int(exercise_dir.name[2:])
                                score = get_label_from_excel(label_root, f"GPP/{category}", subject_id, exercise_num)
                                for video_file in exercise_dir.rglob("*.mp4"):
                                    video_list.append({
                                        'path': str(video_file),
                                        'name': video_file.stem,
                                        'category': f'GPP/{category}',
                                        'subject_id': subject_id,
                                        'exercise_num': exercise_num,
                                        'ground_truth_score': score,
                                        'ground_truth_label': score_to_label(score) if score is not None else None
                                    })
    
    return video_list


def inference_single_video(video_info, pose_model, recognizer, device):
    """
    對單一影片進行推理
    
    Returns:
        dict: 推理結果
    """
    video_path = video_info['path']
    
    # 提取骨架資料
    keypoint, keypoint_score, img_shape, total_frames = process_video_for_inference(
        video_path, pose_model, device
    )
    
    if keypoint is None:
        return {
            'video_name': video_info['name'],
            'video_path': video_path,
            'category': video_info['category'],
            'subject_id': video_info['subject_id'],
            'exercise_num': video_info['exercise_num'],
            'ground_truth_score': video_info['ground_truth_score'],
            'ground_truth_label': video_info['ground_truth_label'],
            'predicted_ts_score': None,
            'predicted_label': None,
            'predicted_label_name': 'failed',
            'confidence': None,
            'prob_low': None,
            'prob_mid': None,
            'prob_high': None,
            'is_confident': False,
            'is_correct': None,
            'total_frames': 0,
            'status': 'failed'
        }
    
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
        return {
            'video_name': video_info['name'],
            'video_path': video_path,
            'category': video_info['category'],
            'subject_id': video_info['subject_id'],
            'exercise_num': video_info['exercise_num'],
            'ground_truth_score': video_info['ground_truth_score'],
            'ground_truth_label': video_info['ground_truth_label'],
            'predicted_ts_score': None,
            'predicted_label': None,
            'predicted_label_name': 'error',
            'confidence': None,
            'prob_low': None,
            'prob_mid': None,
            'prob_high': None,
            'is_confident': False,
            'is_correct': None,
            'total_frames': total_frames,
            'status': 'error'
        }
    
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
    
    # 計算是否正確
    is_correct = None
    if video_info['ground_truth_label'] is not None:
        is_correct = (predicted_label == video_info['ground_truth_label'])
    
    return {
        'video_name': video_info['name'],
        'video_path': video_path,
        'category': video_info['category'],
        'subject_id': video_info['subject_id'],
        'exercise_num': video_info['exercise_num'],
        'ground_truth_score': video_info['ground_truth_score'],
        'ground_truth_label': video_info['ground_truth_label'],
        'ground_truth_label_name': label_to_name(video_info['ground_truth_label']) if video_info['ground_truth_label'] is not None else None,
        'predicted_ts_score': round(ts_score, 2),
        'predicted_label': predicted_label,
        'predicted_label_name': label_to_name(predicted_label),
        'confidence': round(float(p_sorted[0]), 4),
        'prob_low': round(float(p[0]), 4),
        'prob_mid': round(float(p[1]), 4),
        'prob_high': round(float(p[2]), 4),
        'is_confident': confidence_ok,
        'is_correct': is_correct,
        'total_frames': total_frames,
        'status': 'success'
    }


def main():
    print("=" * 60)
    print("影片批次推理工具")
    print("=" * 60)
    
    # 設定裝置
    device = Config.DEVICE
    print(f"使用裝置: {device}")
    
    # 顯示啟用的功能
    print(f"\n啟用的前處理功能:")
    if Config.ENABLE_ONE_EURO_FILTER:
        print(f"  ✓ One Euro Filter (速度自適應平滑)")
        print(f"    - min_cutoff: {Config.ONE_EURO_MIN_CUTOFF}")
        print(f"    - beta: {Config.ONE_EURO_BETA}")
        print(f"  ✓ Conf Gating (置信度閾值: {Config.CONF_GATING_THRESHOLD})")
    else:
        print(f"  ✗ One Euro Filter (已停用)")
    
    if Config.ENABLE_ROOT_CENTER_NORMALIZE:
        print(f"  ✓ Root-Center + Skeleton-Scale Normalize")
    else:
        print(f"  ✗ Root-Center Normalize (已停用)")
    
    if Config.ENABLE_PRE_NORMALIZE_2D:
        print(f"  ✓ PreNormalize2D (與訓練時相同的正規化)")
    else:
        print(f"  ✗ PreNormalize2D (已停用) ⚠️ 注意：這可能導致推理結果異常")
    
    # 檢查檔案是否存在
    assert os.path.exists(Config.CFG_PATH), f"找不到 config: {Config.CFG_PATH}"
    assert os.path.exists(Config.CKPT_PATH), f"找不到 checkpoint: {Config.CKPT_PATH}"
    
    # 載入模型
    print(f"\n載入姿態估計模型: {Config.POSE_MODEL_PATH}")
    pose_model = YOLO(Config.POSE_MODEL_PATH)
    pose_model.to(device)
    
    print(f"載入動作辨識模型: {Config.CKPT_PATH}")
    recognizer = init_recognizer(Config.CFG_PATH, Config.CKPT_PATH, device=device)
    
    # 找出所有影片
    print(f"\n搜尋影片中...")
    video_list = find_all_videos(Config.VIDEO_ROOT, Config.LABEL_ROOT)
    
    if len(video_list) == 0:
        print("找不到任何影片！請檢查路徑設定。")
        return
    
    # 限制影片數量 (測試用)
    if Config.MAX_VIDEOS is not None:
        video_list = video_list[:Config.MAX_VIDEOS]
        print(f"找到影片，限制處理前 {Config.MAX_VIDEOS} 個")
    else:
        print(f"找到 {len(video_list)} 個影片")
    
    # 批次推理
    results = []
    correct_count = 0
    total_with_label = 0
    
    for video_info in tqdm(video_list, desc="推理中"):
        result = inference_single_video(video_info, pose_model, recognizer, device)
        results.append(result)
        
        if result['is_correct'] is not None:
            total_with_label += 1
            if result['is_correct']:
                correct_count += 1
    
    # 儲存結果
    df = pd.DataFrame(results)
    df.to_csv(Config.OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
    print(f"\n結果已儲存至: {Config.OUTPUT_CSV_PATH}")
    
    # 顯示統計
    print("\n" + "=" * 60)
    print("推理結果統計")
    print("=" * 60)
    
    success_count = sum(1 for r in results if r['status'] == 'success')
    failed_count = len(results) - success_count
    
    print(f"總影片數: {len(results)}")
    print(f"成功推理: {success_count}")
    print(f"失敗: {failed_count}")
    
    if total_with_label > 0:
        accuracy = correct_count / total_with_label * 100
        print(f"\n準確率 (有標籤的影片): {correct_count}/{total_with_label} = {accuracy:.2f}%")
    
    # 按類別統計
    print("\n按類別統計:")
    categories = set(r['category'] for r in results)
    for cat in sorted(categories):
        cat_results = [r for r in results if r['category'] == cat]
        cat_correct = sum(1 for r in cat_results if r['is_correct'] == True)
        cat_with_label = sum(1 for r in cat_results if r['is_correct'] is not None)
        if cat_with_label > 0:
            cat_acc = cat_correct / cat_with_label * 100
            print(f"  {cat}: {cat_correct}/{cat_with_label} = {cat_acc:.2f}%")
        else:
            print(f"  {cat}: {len(cat_results)} 個影片 (無標籤)")
    
    # 顯示預測分佈
    print("\n預測標籤分佈:")
    for label_name in ['low', 'mid', 'high']:
        count = sum(1 for r in results if r['predicted_label_name'] == label_name)
        print(f"  {label_name}: {count}")
    
    # 顯示信心度統計
    confident_results = [r for r in results if r['is_confident'] == True]
    print(f"\n高信心度預測: {len(confident_results)}/{success_count}")


if __name__ == "__main__":
    main()
