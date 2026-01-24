import pandas as pd

# 讀取 CSV
df = pd.read_csv(r'c:\Users\WayneKu\Desktop\project_2\inference_results2.csv')

# 選擇重點欄位
key_cols = ['video_name', 'ground_truth_score', 'ground_truth_label_name', 'predicted_ts_score', 'predicted_label_name', 'prob_low', 'prob_mid', 'prob_high', 'is_correct']
df_key = df[key_cols].copy()
df_key.columns = ['Video Name', 'GT Score', 'GT Label', 'Pred Score', 'Pred Label', 'P(low)', 'P(mid)', 'P(high)', 'Correct']

def score_to_label(score):
    """將 clinical TS 分數轉換為類別標籤"""
    if score <= 30:
        return 0   # low
    elif score < 42:
        return 1   # mid
    else:
        return 2   # high


# 計算 Pred Score ±5 區間
def calc_range(row):
    pred = row['Pred Score']
    gt = row['GT Score']
    if gt > pred:
        return f"[{pred:.2f}, {pred + 2.5:.2f}]"
    else:
        return f"[{pred - 2.5:.2f}, {pred:.2f}]"

df_key['Pred ±2.5'] = df_key.apply(calc_range, axis=1)

# 先判斷標籤是否相符，若不相符再檢查 GT Score 是否落在區間內
label_map = {0: 'low', 1: 'mid', 2: 'high'}

def calc_range_correct(row):
    # 先檢查標籤是否相符
    if row['Correct']:
        return True
    
    # 標籤不相符，再檢查區間
    pred = row['Pred Score']
    gt = row['GT Score']
    gt_label = score_to_label(gt)
    
    if gt > pred:
        # 區間為 [pred, pred+2.5]
        lower, upper = pred, pred + 2.5
    else:
        # 區間為 [pred-2.5, pred]
        lower, upper = pred - 2.5, pred
    
    # 檢查區間的標籤範圍
    lower_label = score_to_label(lower)
    upper_label = score_to_label(upper)
    
    # 檢查 GT Score 是否在區間內，或 GT Label 介於區間邊界的標籤之間
    if lower <= gt <= upper:
        # GT 在區間內，檢查區間內任一邊界的標籤與 GT 標籤相符
        return gt_label in [lower_label, upper_label]
    else:
        # GT 不在區間內，但若 GT Label 介於區間邊界的標籤之間也算對
        min_label = min(lower_label, upper_label)
        max_label = max(lower_label, upper_label)
        return min_label <= gt_label <= max_label

df_key['Range Correct'] = df_key.apply(calc_range_correct, axis=1)

# 設定顯示選項
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print("=" * 100)
print("推論結果摘要")
print("=" * 100)
print(df_key.to_string(index=False))
print("=" * 100)

# 儲存結果為 CSV
output_csv_path = r'c:\Users\WayneKu\Desktop\project_2\inference_summary2.csv'
df_key.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
print(f"\n結果已儲存至: {output_csv_path}")

# 計算總體正確率 (標籤相符)
total = len(df)
correct = df['is_correct'].sum()
accuracy = correct / total * 100

# 計算 ±2.5 分區間內的正確率
df['score_diff'] = abs(df['ground_truth_score'] - df['predicted_ts_score'])
within_buffer = (df['score_diff'] <= 2.5).sum()
accuracy_buffer = within_buffer / total * 100

# 計算 Range Correct 正確率
range_correct_count = df_key['Range Correct'].sum()
range_correct_accuracy = range_correct_count / total * 100

print(f"\n總樣本數: {total}")
print(f"正確預測數 (標籤相符): {correct}")
print(f"總體正確率 (標籤相符): {accuracy:.2f}%")
#print(f"\n±2.5 分區間內正確數: {within_2.5}")
#print(f"±2.5 分區間正確率: {accuracy_2.5:.2f}%")
print(f"\nRange Correct 正確數: {range_correct_count}")
print(f"Range Correct 正確率: {range_correct_accuracy:.2f}%")
