import yaml
import pandas as pd


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_leaking_column(train_df: pd.DataFrame, holdout_df: pd.DataFrame, target: str) -> dict:
    extra = list(set(train_df.columns) - set(holdout_df.columns) - {target})
    if not extra:
        return {"present": False}
    col = extra[0]
    corr = float(train_df[col].corr(train_df[target]))
    return {"present": True, "column": col, "target_correlation": round(corr, 4)}


def check_unit_mixup(df: pd.DataFrame, numeric_cols: list[str], group_col: str = "zone") -> dict:
    findings = {"present": False, "details": {}}

    for col in numeric_cols:
        stats = df.groupby(group_col)[col].agg(["min", "mean", "max"])
        overall_median_mean = stats["mean"].median()

        for zone_val, row in stats.iterrows():
            if overall_median_mean > 0:
                ratio = row["mean"] / overall_median_mean
                for factor in [10, 12, 60, 100, 1000]:
                    if 0.8 * factor <= ratio <= 1.2 * factor:
                        findings["present"] = True
                        findings["details"] = {
                            "column": col,
                            "group_column": group_col,
                            "affected_group": zone_val,
                            "factor": factor,
                            "zone_stats": stats.round(2).to_dict(orient="index"),
                        }
                        break

    return findings


def check_sentinel_value(df: pd.DataFrame, numeric_cols: list[str], candidates: list[int] = None) -> dict:
    if candidates is None:
        candidates = [-1, -999, 999, 9999]
    for col in numeric_cols:
        for val in candidates:
            count = int((df[col] == val).sum())
            if count > 0:
                return {"present": True, "column": col, "sentinel": val, "count": count}
    return {"present": False}


def check_duplicate_rows(df: pd.DataFrame) -> dict:
    dup_count = int(df.duplicated().sum())
    return {"present": dup_count > 0, "count": dup_count}


def check_stuck_sensor(df: pd.DataFrame, numeric_cols: list[str], min_run_days: int = 7) -> dict:
    df_sorted = df.drop_duplicates().sort_values("date").reset_index(drop=True)
    findings = {"present": False, "longest_runs": {}}

    for col in numeric_cols:
        run_ids = (df_sorted[col] != df_sorted[col].shift()).cumsum()
        runs = df_sorted.groupby(run_ids).agg(
            value=(col, "first"),
            row_count=(col, "size"),
            start_date=("date", "min"),
            end_date=("date", "max"),
        )
        runs["span_days"] = (
            pd.to_datetime(runs["end_date"]) - pd.to_datetime(runs["start_date"])
        ).dt.days + 1

        top_run = runs.sort_values(["span_days", "row_count"], ascending=False).iloc[0]
        findings["longest_runs"][col] = {
            "value": float(top_run["value"]),
            "row_count": int(top_run["row_count"]),
            "span_days": int(top_run["span_days"]),
            "start_date": str(top_run["start_date"]),
            "end_date": str(top_run["end_date"]),
        }

        if top_run["span_days"] >= min_run_days:
            findings["present"] = True
            findings["column"] = col
            findings["start_date"] = str(top_run["start_date"])
            findings["end_date"] = str(top_run["end_date"])

    return findings


def check_target_typos(df: pd.DataFrame, target: str) -> dict:
    s = df[target].dropna()
    q99 = s.quantile(0.99)
    outliers = s[s > 5 * q99]
    return {"present": len(outliers) > 0, "count": int(len(outliers))}


def check_spelling_variants(train_df: pd.DataFrame, later_df: pd.DataFrame, cat_cols: list[str]) -> dict:
    for col in cat_cols:
        train_levels = set(train_df[col].dropna().unique())
        later_levels = set(later_df[col].dropna().unique())
        if len(train_levels) > len(later_levels):
            return {
                "present": True,
                "column": col,
                "raw_unique_count": len(train_levels),
                "true_levels": len(later_levels),
            }
    return {"present": False}


if __name__ == "__main__":
    cfg = load_params()
    train_df = pd.read_csv(cfg["paths"]["raw_train"])
    later_df = pd.read_csv(cfg["paths"]["raw_later"])
    holdout_df = pd.read_csv(cfg["paths"]["holdout"])
    num_cols = cfg["features"]["numeric"]
    cat_cols = cfg["features"]["categorical"]
    target = cfg["features"]["target"]

    report = {
        "leaking_column": check_leaking_column(train_df, holdout_df, target),
        "unit_mixup": check_unit_mixup(train_df, num_cols),
        "sentinel_value": check_sentinel_value(train_df, num_cols),
        "duplicate_rows": check_duplicate_rows(train_df),
        "stuck_sensor": check_stuck_sensor(train_df, num_cols),
        "target_typos": check_target_typos(train_df, target),
        "spelling_variants": check_spelling_variants(train_df, later_df, cat_cols),
    }
    print(yaml.safe_dump(report, sort_keys=False))