import pandas as pd
import numpy as np
import json
import os

INPUT_FILE = 'maccs_bandgap.csv'
LABEL_COL = 'Performance'


def filter_by_label_corr(data, label_col, label_threshold):
    """按与标签的 |pearson| 绝对值阈值过滤特征。"""
    pearson_corr = data.corr(method='pearson')[label_col].drop(label_col)
    keep_cols = pearson_corr[pearson_corr.abs() > label_threshold].index.tolist()
    return data[keep_cols + [label_col]], keep_cols, pearson_corr


def filter_by_inter_corr(X, y, inter_threshold, label_corr):
    """去除特征之间互相关系数大于 inter_threshold 的特征，每次保留与标签相关性绝对值更大的那个。"""
    cols = list(X.columns)
    label_corr_map = label_corr.reindex(cols).abs()

    # 循环迭代：找到当前相关性最高的一对，若 |corr| > inter_threshold，移除与标签相关性较小的那个
    corr_matrix = X.corr().abs()
    # 转为可写 numpy 数组后将对角线置 0，再重建 DataFrame
    corr_arr = corr_matrix.to_numpy().copy()
    np.fill_diagonal(corr_arr, 0.0)
    corr_matrix = pd.DataFrame(corr_arr, index=corr_matrix.index, columns=corr_matrix.columns)
    removed = set()
    while True:
        # 仅在当前剩余列上找最大值
        sub = corr_matrix.loc[cols, cols]
        if sub.empty:
            break
        max_val = sub.values.max()
        if max_val <= inter_threshold:
            break
        # 找到最大值的索引对
        idx = np.unravel_index(np.argmax(sub.values), sub.shape)
        f1, f2 = sub.index[idx[0]], sub.index[idx[1]]
        # 保留与标签相关性更大的
        keep, drop = (f1, f2) if label_corr_map[f1] >= label_corr_map[f2] else (f2, f1)
        cols.remove(drop)
        removed.add(drop)
    return cols


def run_experiment(data, label_col, label_threshold, inter_threshold, output_csv, output_json):
    print(f"\n===== 实验: label|pearson|>{label_threshold}, 特征间|pearson|>{inter_threshold} =====")
    # 第一步：按与标签的相关性过滤
    filtered, kept_cols, label_corr = filter_by_label_corr(data, label_col, label_threshold)
    print(f"按标签相关性 > {label_threshold} 过滤后剩余特征数: {len(kept_cols)}")
    # 第二步：去除特征间高相关
    final_cols = filter_by_inter_corr(filtered.drop(columns=[label_col]), filtered[label_col],
                                      inter_threshold, label_corr)
    print(f"按特征间相关性 > {inter_threshold} 去冗余后剩余特征数: {len(final_cols)}")
    # 保存
    out_df = data[final_cols + [label_col]]
    out_df.to_csv(output_csv, index=False)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(final_cols, f, ensure_ascii=False, indent=4)
    print(f"✅ 已保存: {output_csv}")
    print(f"✅ 已保存: {output_json}")
    return final_cols


def main():
    data = pd.read_csv(INPUT_FILE)
    print(f"原始数据形状: {data.shape}")

    experiments = [
        # (label_threshold, inter_threshold, csv_name, json_name)
        (0.1,  0.9,  'maccs_bandgap_cleaned_pearson_gt_01_corr_09.csv',   'maccs_selected_features_gt_01_corr_09.json'),
        (0.1,  0.98, 'maccs_bandgap_cleaned_pearson_gt_01_corr_098.csv',  'maccs_selected_features_gt_01_corr_098.json'),
        (0.05, 0.95, 'maccs_bandgap_cleaned_pearson_gt_005_corr_095.csv', 'maccs_selected_features_gt_005_corr_095.json'),
        (0.15, 0.95, 'maccs_bandgap_cleaned_pearson_gt_015_corr_095.csv', 'maccs_selected_features_gt_015_corr_095.json'),
    ]

    results = {}
    for lt, it, csv_name, json_name in experiments:
        cols = run_experiment(data, LABEL_COL, lt, it, csv_name, json_name)
        results[csv_name] = len(cols)

    print("\n===== 汇总 =====")
    for k, v in results.items():
        print(f"{k}: {v} 个特征")


if __name__ == '__main__':
    main()
