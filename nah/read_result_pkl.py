import pickle, numpy as np

pkl_path = r"C:\Users\WayneKu\Desktop\project_2\skeleton_data.pkl"  # 你實際的 pkl 路徑
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

# 依你的 pkl 結構可能不同，下面給常見格式：data['keypoint'] or data[0]['keypoint']
sample = data[0] if isinstance(data, list) else data["data_infos"][0]
kp = sample["keypoint"]          # (T,V,2) or (M,T,V,2)
sc = sample.get("keypoint_score", None)

print("kp shape:", np.array(kp).shape)
arr = np.array(kp).astype(np.float32)
print("kp mean/std:", arr.mean(), arr.std(), "min/max:", arr.min(), arr.max())
if sc is not None:
    sca = np.array(sc).astype(np.float32)
    print("sc mean/std:", sca.mean(), sca.std(), "min/max:", sca.min(), sca.max())
import pickle, numpy as np

pkl_path = r"C:\Users\WayneKu\Desktop\project_2\skeleton_data.pkl"  # 你實際的 pkl 路徑
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

# 依你的 pkl 結構可能不同，下面給常見格式：data['keypoint'] or data[0]['keypoint']
sample = data[0] if isinstance(data, list) else data["data_infos"][0]
kp = sample["keypoint"]          # (T,V,2) or (M,T,V,2)
sc = sample.get("keypoint_score", None)

print("kp shape:", np.array(kp).shape)
arr = np.array(kp).astype(np.float32)
print("kp mean/std:", arr.mean(), arr.std(), "min/max:", arr.min(), arr.max())
if sc is not None:
    sca = np.array(sc).astype(np.float32)
    print("sc mean/std:", sca.mean(), sca.std(), "min/max:", sca.min(), sca.max())
