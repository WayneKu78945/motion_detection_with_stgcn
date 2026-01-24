"""
讀取並檢視 pkl 骨架資料檔案
"""

import pickle
import numpy as np
from pathlib import Path

# ====== 設定 ======
PKL_PATH = r"C:\Users\WayneKu\Desktop\project_2\skeleton_data.pkl"


def load_pkl(pkl_path):
    """載入 pkl 檔案"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    return data


def show_summary(data):
    """顯示資料摘要"""
    print("=" * 60)
    print("PKL 檔案摘要")
    print("=" * 60)
    
    # 顯示 split 資訊
    print(f"\n【Split 資訊】")
    for key, value in data['split'].items():
        print(f"  {key}: {len(value)} 個影片")
    
    # 顯示 annotations 資訊
    annotations = data['annotations']
    print(f"\n【Annotations 資訊】")
    print(f"  總數量: {len(annotations)} 個")
    
    if len(annotations) > 0:
        # 分數統計
        all_labels = [anno['label'] for anno in annotations]
        print(f"\n【分數統計】")
        print(f"  最小分數: {min(all_labels):.2f}")
        print(f"  最大分數: {max(all_labels):.2f}")
        print(f"  平均分數: {np.mean(all_labels):.2f}")
        print(f"  標準差: {np.std(all_labels):.2f}")
        
        # 幀數統計
        all_frames = [anno['total_frames'] for anno in annotations]
        print(f"\n【幀數統計】")
        print(f"  最少幀數: {min(all_frames)}")
        print(f"  最多幀數: {max(all_frames)}")
        print(f"  平均幀數: {np.mean(all_frames):.1f}")
        
        # 顯示範例
        sample = annotations[0]
        print(f"\n【範例資料 (第 1 個)】")
        print(f"  frame_dir: {sample['frame_dir']}")
        print(f"  label (分數): {sample['label']}")
        print(f"  score (分數): {sample['score']}")
        #print(f"  img_shape: {sample['img_shape']}")
        print(f"  total_frames: {sample['total_frames']}")
        #print(f"  keypoint shape: {sample['keypoint'].shape}")
        #print(f"  keypoint_score shape: {sample['keypoint_score'].shape}")
    total_frames = sum(all_frames)
    print(f"------------------------------------------")
    print(f"  總幀數: {total_frames}\n")


def list_all_videos(data):
    """列出所有影片資訊"""
    print("\n" + "=" * 60)
    print("所有影片列表")
    print("=" * 60)
    
    annotations = data['annotations']
    for i, anno in enumerate(annotations):
        print(f"{i+1:3d}. {anno['frame_dir']:<50} | 分數: {anno['label']:6.2f} | 幀數: {anno['total_frames']}")



def get_video_by_name(data, video_name):
    """根據影片名稱取得資料"""
    for anno in data['annotations']:
        if anno['frame_dir'] == video_name:
            return anno
    return None


def show_video_detail(anno):
    """顯示單一影片詳細資訊"""
    print("\n" + "=" * 60)
    print(f"影片詳細資訊: {anno['frame_dir']}")
    print("=" * 60)
    
    print(f"  label (分數): {anno['label']}")
    print(f"  img_shape: {anno['img_shape']}")
    print(f"  original_shape: {anno['original_shape']}")
    print(f"  total_frames: {anno['total_frames']}")
    print(f"  keypoint shape: {anno['keypoint'].shape}")
    print(f"  keypoint_score shape: {anno['keypoint_score'].shape}")
    
    # 顯示前 5 幀的關鍵點置信度平均
    kp_scores = anno['keypoint_score']  # (M, T, V)
    print(f"\n  前 5 幀關鍵點置信度平均:")
    for t in range(min(5, kp_scores.shape[1])):
        avg_score = np.mean(kp_scores[0, t, :])
        print(f"    第 {t+1} 幀: {avg_score:.3f}")


def export_to_csv(data, output_path):
    """將影片資訊匯出為 CSV"""
    import csv
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['影片名稱','label', '分數'])
        
        for anno in data['annotations']:
            writer.writerow([
                anno['path_name'],
                anno['frame_dir'],
                anno['label'],
                anno['score'],
                anno['total_frames'],
                #anno['img_shape'][0],
                #anno['img_shape'][1]
            ])
    
    print(f"\n已匯出至: {output_path}")


def main():
    # 載入資料
    print(f"載入檔案: {PKL_PATH}")
    data = load_pkl(PKL_PATH)
    
    # 顯示摘要
    show_summary(data)
    
    # 列出所有影片 (可選，如果影片很多可以註解掉)
    # list_all_videos(data)
    
    # 匯出 CSV (可選)
    export_to_csv(data, "skeleton_data_summary.csv")
    
    # 查詢特定影片 (範例)
    # video_name = "Blur_rgb011214_103748"
    # anno = get_video_by_name(data, video_name)
    # if anno:
    #     show_video_detail(anno)


if __name__ == "__main__":
    main()
