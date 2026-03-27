import os
import re
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


# ================= 1. 参数统计（保持你原逻辑） =================
def generate_params_logic(data_input, output_path):
    """标准化参数生成逻辑：4-sigma 盖帽 + Max/Min 记录"""
    data = data_input.copy()
    cols_to_process = [col for col in data.columns if col != "time"]

    print(f"--- 正在为 {os.path.basename(output_path)} 计算标准化参数 ---")
    column_stats = []

    for col in cols_to_process:
        series = pd.to_numeric(data[col], errors="coerce")
        if series.dropna().empty:
            print(f"    [跳过列] {col}: 无有效数值数据")
            continue

        mean = series.mean()
        std = series.std() + 1e-5
        upper = mean + 4 * std
        lower = mean - 4 * std
        series = series.clip(lower=lower, upper=upper)

        column_stats.append({"Column": col, "Maxv": series.max(), "Minv": series.min()})

    pd.DataFrame(column_stats).to_csv(output_path, index=False)
    print("    [成功] 参数文件已保存。")


# ================= 2. 文件匹配 =================
def _discover_common_dates(turbine_dir, radar_dir):
    t_files = {
        re.search(r"(\d{4}-\d{2}-\d{2})", f).group(1): f
        for f in os.listdir(turbine_dir)
        if "turbine_" in f and f.endswith(".csv") and re.search(r"(\d{4}-\d{2}-\d{2})", f)
    }
    r_files = {
        re.search(r"(\d{4}-\d{2}-\d{2})", f).group(1): f
        for f in os.listdir(radar_dir)
        if "tower_" in f and f.endswith(".csv") and re.search(r"(\d{4}-\d{2}-\d{2})", f)
    }
    common_dates = sorted(set(t_files.keys()) & set(r_files.keys()))
    return common_dates, t_files, r_files


def _sec_from_hms_series(hms: pd.Series) -> np.ndarray:
    """向量化 HH:MM:SS -> 秒"""
    return pd.to_timedelta(hms).dt.total_seconds().astype(np.int64).to_numpy()


# ================= 3. 主函数（两遍扫描 + 日内numpy化 + 流式写出） =================
def preprocess_wind_data_speed_iforest_fast(
    turbine_dir,
    radar_dir,
    output_dir,
    t=60,
    min_valid_points=30,          # 每分钟窗口有效秒点 >= 30
    max_total_if_samples=300000,
    per_day_if_sample=20000,
    random_state=42,
):
    os.makedirs(output_dir, exist_ok=True)

    common_dates, t_files, r_files = _discover_common_dates(turbine_dir, radar_dir)
    if not common_dates:
        print("[错误] turbine 和 tower 没有可对齐的共同日期文件。")
        return

    feature_candidates = ["NacWdSpdFltL_float", "NacWdSpdFltS_float", "GriW_float"]

    # ====== 用第一天 turbine 的表头确定“前46列”（不读数据）======
    first_turb_path = os.path.join(turbine_dir, t_files[common_dates[0]])
    turb_cols_all = pd.read_csv(first_turb_path, nrows=0).columns.tolist()
    if "时间" not in turb_cols_all:
        print("[错误] turbine 文件缺少 '时间' 列，无法处理。")
        return

    turb_all_feats_in_order = [c for c in turb_cols_all if c != "时间"]
    turb_feats_46 = turb_all_feats_in_order[:46]
    print(f"[turbine] 选用特征列数: {len(turb_feats_46)} (取原 turbine 特征前46列)")

    turb_usecols = ["时间"] + list(dict.fromkeys(turb_feats_46 + feature_candidates))
    radar_usecols = ["时间", "WS_145Cal"]

    # =========================
    # Pass-1：采样训练 IF + streaming 判定恒定列
    # =========================
    if_samples = []
    const_first_val = {}
    const_is_constant = {c: True for c in turb_feats_46}

    def _update_constant_state(df_merged: pd.DataFrame):
        for c in turb_feats_46:
            if c not in df_merged.columns:
                continue
            s = pd.to_numeric(df_merged[c], errors="coerce").dropna()
            if s.empty:
                continue
            if c not in const_first_val:
                const_first_val[c] = s.iloc[0]
                if s.nunique() > 1:
                    const_is_constant[c] = False
            else:
                if const_is_constant[c]:
                    if (s != const_first_val[c]).any():
                        const_is_constant[c] = False

    print("\n[Pass-1] 抽样构建 IF 训练集 + 判定恒定列 ...")
    total_now = 0
    for date_str in common_dates:
        turb_path = os.path.join(turbine_dir, t_files[date_str])
        radar_path = os.path.join(radar_dir, r_files[date_str])

        df_turb = pd.read_csv(turb_path, usecols=lambda c: c in turb_usecols, low_memory=False)
        df_radar = pd.read_csv(radar_path, usecols=lambda c: c in radar_usecols, low_memory=False)
        merged = pd.merge(df_turb, df_radar, on="时间", how="inner")
        if merged.empty:
            continue

        _update_constant_state(merged)

        top_features = [f for f in feature_candidates if f in merged.columns]
        model_cols = ["WS_145Cal"] + top_features

        ws = pd.to_numeric(merged["WS_145Cal"], errors="coerce")
        mask_out = (ws < 1) | (ws > 60) | ws.isna()

        df_if_day = merged.loc[~mask_out, model_cols].copy()
        if df_if_day.empty:
            continue

        if len(df_if_day) > per_day_if_sample:
            df_if_day = df_if_day.sample(n=per_day_if_sample, random_state=random_state)

        if_samples.append(df_if_day)
        total_now += len(df_if_day)
        if total_now >= max_total_if_samples:
            break

    if not if_samples:
        print("[错误] Pass-1 未抽到任何可用于 IF 的训练样本。")
        return

    df_if_train = pd.concat(if_samples, ignore_index=True)
    df_if_train = df_if_train.apply(pd.to_numeric, errors="coerce").ffill().bfill()

    print(f"[Pass-1] IF 训练样本量: {len(df_if_train)} 行")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_if_train)

    print("[Pass-1] 训练 IsolationForest(contamination=0.1) ...")
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.1,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_scaled)

    constant_cols = [c for c in turb_feats_46 if const_is_constant.get(c, True)]
    variable_cols = [c for c in turb_feats_46 if c not in constant_cols]
    print(f"[turbine] 前46特征里：全局恒定特征(剔除): {len(constant_cols)}")
    print(f"[turbine] 前46特征里：全局变化特征(保留): {len(variable_cols)}")

    # =========================
    # Pass-2：逐日 IF 预测 + 日内numpy化窗口 + append 输出
    # =========================
    tower_path = os.path.join(output_dir, "tower_TI.csv")
    turbine_path = os.path.join(output_dir, "turbine_TI.csv")

    for p in [tower_path, turbine_path]:
        if os.path.exists(p):
            os.remove(p)

    tower_header_written = False
    turbine_header_written = False

    total_rows = 0
    low_count = 0
    high_count = 0
    nan_count = 0
    iso_count = 0
    anomaly_union_count = 0
    dropped_nan_windows = 0

    print("\n[Pass-2] 逐日生成窗口并写入 ...")
    for date_str in common_dates:
        turb_path = os.path.join(turbine_dir, t_files[date_str])
        radar_path = os.path.join(radar_dir, r_files[date_str])

        df_turb = pd.read_csv(turb_path, usecols=lambda c: c in turb_usecols, low_memory=False)
        df_radar = pd.read_csv(radar_path, usecols=lambda c: c in radar_usecols, low_memory=False)
        day_df = pd.merge(df_turb, df_radar, on="时间", how="inner")
        if day_df.empty:
            continue

        day_df = day_df.sort_values("时间").reset_index(drop=True)
        n = len(day_df)
        total_rows += n

        sec = _sec_from_hms_series(day_df["时间"])
        ws_all = pd.to_numeric(day_df["WS_145Cal"], errors="coerce").to_numpy()

        mask_low = ws_all < 1
        mask_high = ws_all > 60
        mask_nan = ~np.isfinite(ws_all)
        mask_out_of_range = mask_low | mask_high | mask_nan

        low_count += int(mask_low.sum())
        high_count += int(mask_high.sum())
        nan_count += int(mask_nan.sum())

        top_features = [f for f in feature_candidates if f in day_df.columns]
        model_cols = ["WS_145Cal"] + top_features

        iso_mask_full = np.zeros(n, dtype=bool)
        ok_idx = np.where(~mask_out_of_range)[0]
        if ok_idx.size > 0:
            df_if_day = day_df.loc[ok_idx, model_cols].copy()
            df_if_day = df_if_day.apply(pd.to_numeric, errors="coerce").ffill().bfill()
            X_day = scaler.transform(df_if_day)
            preds = iso.predict(X_day)
            iso_mask_full[ok_idx] = (preds == -1)

        iso_count += int(iso_mask_full.sum())

        base_anom = mask_out_of_range | iso_mask_full
        anomaly_union_count += int(base_anom.sum())

        cols_exist_46 = [c for c in turb_feats_46 if c in day_df.columns]
        if cols_exist_46:
            turb46_all = day_df[cols_exist_46].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            turb_missing_any = np.isnan(turb46_all).any(axis=1)
        else:
            turb_missing_any = np.ones(n, dtype=bool)

        ws_missing = ~np.isfinite(ws_all)
        missing_any_row = turb_missing_any | ws_missing

        cols_exist_var = [c for c in variable_cols if c in day_df.columns]
        turbvar_all = None
        if cols_exist_var:
            turbvar_all = day_df[cols_exist_var].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

        starts = np.arange(0, n - t + 1, t)
        if starts.size == 0:
            continue

        is_cont = (sec[starts + t - 1] - sec[starts]) == (t - 1)
        starts = starts[is_cont]

        tower_records = []
        turbine_records = []
        day_win, skip_gap, skip_filter = 0, int((~is_cont).sum()), 0

        print(f"\n>>>> 日期: {date_str} | 对齐后行数: {n} | 连续窗口候选: {len(starts)}")

        for s in starts:
            e = s + t

            ok = (~base_anom[s:e]) & (~missing_any_row[s:e]) & np.isfinite(ws_all[s:e])
            valid_ws = ws_all[s:e][ok]
            valid_n = int(valid_ws.size)  # ✅ 路线A需要保存 n_i

            if valid_n >= int(min_valid_points):
                speed_mean = float(valid_ws.mean())
                speed_std = float(valid_ws.std(ddof=0))  # ✅ ddof=0（总体std，路线A严格等价）
                if (not np.isfinite(speed_mean)) or (not np.isfinite(speed_std)):
                    dropped_nan_windows += 1
                    continue

                ti_val = speed_std / (speed_mean + 1e-9)
                if not np.isfinite(ti_val):
                    dropped_nan_windows += 1
                    continue

                start_time_str = day_df.loc[s, "时间"]
                full_time = f"{date_str} {start_time_str}"

                tower_records.append(
                    {
                        "time": full_time,
                        "TI": ti_val,
                        "speed_mean": speed_mean,
                        "speed_std": speed_std,
                        "speed_n": valid_n,  # ✅ 新增：该分钟有效秒点数
                        "speed_std_log": float(np.log(speed_std + 1e-12)),
                        "speed_max": float(valid_ws.max()),
                        "speed_min": float(valid_ws.min()),
                    }
                )

                turb_feat = {"time": full_time}
                if turbvar_all is not None and cols_exist_var:
                    sub_ok = turbvar_all[s:e][ok]

                    mean_s = np.nanmean(sub_ok, axis=0)
                    std_s = np.nanstd(sub_ok, axis=0, ddof=1)

                    if sub_ok.shape[0] >= 2:
                        diff_s = np.nanmean(np.abs(np.diff(sub_ok, axis=0)), axis=0)
                    else:
                        diff_s = np.full(sub_ok.shape[1], np.nan)

                    ramp_s = np.nanmax(sub_ok, axis=0) - np.nanmin(sub_ok, axis=0)

                    for j, c in enumerate(cols_exist_var):
                        turb_feat[f"{c}_mean"] = mean_s[j]
                        turb_feat[f"{c}_std"] = std_s[j]
                        turb_feat[f"{c}_diff"] = diff_s[j]
                        turb_feat[f"{c}_ramp"] = ramp_s[j]

                turbine_records.append(turb_feat)
                day_win += 1
            else:
                skip_filter += 1

        print(f"    [当日总结] 有效窗口: {day_win} | 点数不足丢弃: {skip_filter} | 间断跳过(预过滤): {skip_gap}")

        if tower_records:
            pd.DataFrame(tower_records).to_csv(
                tower_path, index=False, mode="a", header=not tower_header_written
            )
            tower_header_written = True

        if turbine_records:
            df_turb_day = pd.DataFrame(turbine_records)
            if not df_turb_day.empty:
                cols = ["time"] + [c for c in df_turb_day.columns if c != "time"]
                df_turb_day = df_turb_day[cols]
            df_turb_day.to_csv(
                turbine_path, index=False, mode="a", header=not turbine_header_written
            )
            turbine_header_written = True

    print("\n" + "=" * 40)
    print("数据异常处理汇总报告（全局）")
    print("-" * 40)
    print(f"处理总行数:              {total_rows}")
    print(f"类别1: 风速过低(<1):     {low_count}")
    print(f"类别2: 风速过高(>60):      {high_count}")
    print(f"类别3: 风速缺失/非数(NaN): {nan_count}")
    print(f"类别4: 算法识别异常(IF):   {iso_count}")
    print("-" * 40)
    print(f"异常总数(并集标志1):       {anomaly_union_count}")
    print(f"全局异常率:               {anomaly_union_count / max(total_rows, 1):.2%}")
    print("=" * 40)

    if constant_cols:
        const_path = os.path.join(output_dir, "turbine_constant_cols.txt")
        with open(const_path, "w", encoding="utf-8") as f:
            for c in constant_cols:
                f.write(c + "\n")
        print(f">>>> 已保存全局恒定列名单: {const_path}")

    # 参数文件（对聚合后的分钟级数据做统计）
    if os.path.exists(tower_path):
        df_tower_out = pd.read_csv(tower_path)
        generate_params_logic(df_tower_out, os.path.join(output_dir, "tower_TI_params.csv"))
    else:
        print("\n[错误] 处理结束，未产生任何有效窗口数据。")
        return

    if os.path.exists(turbine_path):
        df_turb_out = pd.read_csv(turbine_path)
        generate_params_logic(df_turb_out, os.path.join(output_dir, "turbine_TI_params.csv"))

    print("\n>>>> 逐文件 + 日内numpy化 加速版完成！")
    print(f">>>> 因 TI/std NaN/Inf 剔除窗口数: {dropped_nan_windows}")
    print(f">>>> 输出目录: {output_dir}")


# ================= 运行配置 =================
if __name__ == "__main__":
    TURBINE_DIR = "./turbine"
    RADAR_DIR = "./tower"
    OUTPUT_DIR = "./gru_final/datasets/ShuangBa/TI"
    WINDOW_SIZE = 60  # 秒级 -> 1分钟聚合

    preprocess_wind_data_speed_iforest_fast(
        turbine_dir=TURBINE_DIR,
        radar_dir=RADAR_DIR,
        output_dir=OUTPUT_DIR,
        t=WINDOW_SIZE,
        min_valid_points=30,
        max_total_if_samples=300000,
        per_day_if_sample=20000,
        random_state=42,
    )
