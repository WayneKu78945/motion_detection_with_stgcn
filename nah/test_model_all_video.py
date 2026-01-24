import os
import cv2
import glob
import csv
import numpy as np
from pathlib import Path

import torch
from ultralytics import YOLO

from mmengine.config import Config
from mmengine.dataset import Compose, default_collate
from mmaction.apis import init_recognizer

# ================== 路徑設定 ==================
CFG_PATH = r"C:\Users\WayneKu\Desktop\project_2\mmaction2\configs\skeleton\stgcn\mystgcn_joint.py"
CKPT_PATH = r"C:\Users\WayneKu\Desktop\project_2\stgcn_joint.pth"
VIDEO_ROOT = r"C:\Users\WayneKu\Desktop\project_2\video"
OUTPUT_CSV = r"C:\Users\WayneKu\Desktop\project_2\test_results.csv"

DEVICE = "cuda:0"
YOLO_POSE_WEIGHTS = "yolo26x-pose.pt"
VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']

CLASS_NAMES = ['low', 'mid', 'high']
CLASS_TO_TS = np.array([15, 36, 46], dtype=np.float32)
# =================================================


# ---- torch.load patch（你原本那段保留）----
_old_torch_load = torch.load
def _torch_load_patch(*args, **kwargs):
    try:
        kwargs.setdefault("weights_only", False)
    except Exception:
        pass
    return _old_torch_load(*args, **kwargs)
torch.load = _torch_load_patch


def find_all_videos(root_dir):
    video_files = []
    for ext in VIDEO_EXTENSIONS:
        pattern = os.path.join(root_dir, '**', f'*{ext}')
        video_files.extend(glob.glob(pattern, recursive=True))
        pattern_upper = os.path.join(root_dir, '**', f'*{ext.upper()}')
        video_files.extend(glob.glob(pattern_upper, recursive=True))
    return sorted(set(video_files))


def get_video_info_from_path(video_path, root_dir):
    rel_path = os.path.relpath(video_path, root_dir)
    parts = Path(rel_path).parts
    return {
        'category': parts[0] if len(parts) > 0 else '',
        'subcategory': parts[1] if len(parts) > 1 else '',
        'subject_id': parts[2] if len(parts) > 2 else '',
        'session': parts[3] if len(parts) > 3 else '',
        'filename': os.path.basename(video_path)
    }


def pick_best_person(xy, conf):
    if xy is None or conf is None or len(xy) == 0:
        return None, None
    best = int(np.argmax(conf.mean(axis=1)))
    return xy[best], conf[best]


def video_to_skeleton_yolo(video_path, pose_model, num_joints=17):
    """
    回傳:
      keypoint: (1, T, V, 2)
      keypoint_score: (1, T, V)
      img_shape: (H, W)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    all_kp = []
    all_sc = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        r = pose_model(frame, verbose=False)[0]

        if r.keypoints is None or len(r.keypoints) == 0:
            kp = np.zeros((num_joints, 2), dtype=np.float32)
            sc = np.zeros((num_joints,), dtype=np.float32)
        else:
            xy = r.keypoints.xy.cpu().numpy()      # (P, 17, 2)
            cf = r.keypoints.conf.cpu().numpy()    # (P, 17)
            kp1, sc1 = pick_best_person(xy, cf)
            if kp1 is None:
                kp = np.zeros((num_joints, 2), dtype=np.float32)
                sc = np.zeros((num_joints,), dtype=np.float32)
            else:
                kp = kp1.astype(np.float32)
                sc = sc1.astype(np.float32)
                if kp.shape[0] != num_joints:
                    kp2 = np.zeros((num_joints, 2), dtype=np.float32)
                    sc2 = np.zeros((num_joints,), dtype=np.float32)
                    m = min(num_joints, kp.shape[0])
                    kp2[:m] = kp[:m]
                    sc2[:m] = sc[:m]
                    kp, sc = kp2, sc2

        all_kp.append(kp)
        all_sc.append(sc)

    cap.release()

    if len(all_kp) == 0:
        raise RuntimeError("Video has 0 frames?")

    keypoint = np.stack(all_kp, axis=0)[None, ...]         # (1, T, V, 2)
    keypoint_score = np.stack(all_sc, axis=0)[None, ...]   # (1, T, V)
    return keypoint, keypoint_score, (H, W)


def process_single_video(video_path, recognizer, pose_model, test_pipeline, num_joints=17):
    try:
        keypoint, keypoint_score, img_shape = video_to_skeleton_yolo(
            video_path, pose_model, num_joints=num_joints
        )
        T = keypoint.shape[1]
        print("T =", T,
              "kp mean/std =", float(keypoint.mean()), float(keypoint.std()),
              "sc mean/std =", float(keypoint_score.mean()), float(keypoint_score.std()),
              "kp nonzero =", int(np.count_nonzero(keypoint)),
              "sc nonzero =", int(np.count_nonzero(keypoint_score)))

        data = dict(
            keypoint=keypoint,
            keypoint_score=keypoint_score,
            img_shape=img_shape,
            total_frames=T,
            label=-1
        )

        packed = test_pipeline(data)
        batch = default_collate([packed])

        x = batch["inputs"]
        if isinstance(x, (list, tuple)):
            x = x[0]

        # pipeline 通常吐 (B, num_clips, num_person, T, V, C)
        # 取第一個 clip -> (B, num_person, T, V, C) = (N,M,T,V,C)
        if x.ndim == 6:
            x = x[:, 0]  # (B, M, T, V, C)
        elif x.ndim != 5:
            raise RuntimeError(f"Unexpected inputs shape: {tuple(x.shape)}")

        x = x.to(DEVICE)
        print("[DEBUG] x shape to backbone:", tuple(x.shape))

        recognizer.eval()
        with torch.no_grad():
            feat = recognizer.backbone(x)
            if isinstance(feat, (tuple, list)):
                feat = feat[0]

            out = recognizer.cls_head(feat)
            if isinstance(out, dict) and "cls_score" in out:
                cls_score = out["cls_score"]
            else:
                cls_score = out

            logits = cls_score[0].detach().float().cpu()
            p = torch.softmax(logits, dim=0).numpy()

        final_label = int(p.argmax())
        label_name = ['low', 'mid', 'high'][final_label]
        ts_score = float((p * np.array([15, 36, 46], dtype=np.float32)).sum())

        return {
            'success': True,
            'ts_score': ts_score,
            'final_label': final_label,
            'label_name': label_name,
            'prob_low': float(p[0]),
            'prob_mid': float(p[1]),
            'prob_high': float(p[2]),
            'total_frames': int(T),
            'error': ''
        }

    except Exception as e:
        return {
            'success': False,
            'ts_score': -1,
            'final_label': -1,
            'label_name': 'error',
            'prob_low': -1,
            'prob_mid': -1,
            'prob_high': -1,
            'total_frames': 0,
            'error': str(e)
        }


def main():
    assert os.path.exists(CFG_PATH), f"Missing config: {CFG_PATH}"
    assert os.path.exists(CKPT_PATH), f"Missing checkpoint: {CKPT_PATH}"
    assert os.path.exists(VIDEO_ROOT), f"Missing video root: {VIDEO_ROOT}"

    print("[INFO] Loading recognizer...")
    recognizer = init_recognizer(CFG_PATH, CKPT_PATH, device=DEVICE)
    print("[DEBUG] backbone:", type(recognizer.backbone))
    print("[DEBUG] data_bn.num_features:", recognizer.backbone.data_bn.num_features)

    cfg = Config.fromfile(CFG_PATH)
    test_pipeline = Compose(cfg.test_pipeline)

    print("[INFO] Loading YOLO pose model...")
    pose_model = YOLO(YOLO_POSE_WEIGHTS)

    num_joints = 17
    print("[INFO] Using num_joints =", num_joints)

    print("[INFO] Searching videos in:", VIDEO_ROOT)
    video_files = find_all_videos(VIDEO_ROOT)
    print("[INFO] Found", len(video_files), "video files")

    results = []
    for i, video_path in enumerate(video_files):
        print(f"\n[{i+1}/{len(video_files)}] Processing: {video_path}")
        info = get_video_info_from_path(video_path, VIDEO_ROOT)

        r = process_single_video(video_path, recognizer, pose_model, test_pipeline, num_joints=num_joints)
        r.update({
            'video_path': video_path,
            'category': info['category'],
            'subcategory': info['subcategory'],
            'subject_id': info['subject_id'],
            'session': info['session'],
            'filename': info['filename']
        })
        results.append(r)

        if r['success']:
            print(f"  -> TS Score: {r['ts_score']:.2f}, Label: {r['label_name']}")
            print(f"     Probs: low={r['prob_low']:.4f}, mid={r['prob_mid']:.4f}, high={r['prob_high']:.4f}")
        else:
            print("  -> ERROR:", r['error'])

    print("\n[INFO] Saving results to:", OUTPUT_CSV)
    fieldnames = [
        'video_path', 'category', 'subcategory', 'subject_id', 'session', 'filename',
        'success', 'ts_score', 'final_label', 'label_name',
        'prob_low', 'prob_mid', 'prob_high', 'total_frames', 'error'
    ]
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    print("[INFO] Done. CSV saved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
