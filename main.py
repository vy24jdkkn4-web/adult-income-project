from pathlib import Path
import pandas as pd
import numpy as np


class DataValidationError(Exception):
    """数据校验异常"""
    pass


class AdultDataProcessor:
    COLUMNS = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week",
        "native_country", "income"
    ]

    def __init__(self, data_path):
        self.data_path = Path(data_path)

    def load(self):
        if not self.data_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {self.data_path}")
        df = pd.read_csv(
            self.data_path,
            names=self.COLUMNS,
            skipinitialspace=True,
            na_values="?"
        )
        if df.empty:
            raise DataValidationError("数据为空")
        missing_cols = set(self.COLUMNS) - set(df.columns)
        if missing_cols:
            raise DataValidationError(f"缺少列: {missing_cols}")
        return df

    def clean(self, df):
        df = df.copy()
        df["income"] = (
            df["income"].astype(str).str.strip()
            .map({"<=50K": 0, ">50K": 1})
        )
        if df["income"].isna().any():
            raise DataValidationError("income 列存在无法映射的取值")
        df = df.drop(columns=["fnlwgt", "education"], errors="ignore")
        df = df.dropna().reset_index(drop=True)
        if df.empty:
            raise DataValidationError("清洗后数据为空")
        return df

    def summarize(self, df):
        info = {
            "shape": df.shape,
            "missing": df.isna().sum().to_dict(),
            "target_rate": float(df["income"].mean()),
            "dtypes": df.dtypes.astype(str).to_dict()
        }
        print("数据形状:", info["shape"])
        print("目标正类比例:", round(info["target_rate"], 4))
        print("缺失值:\n", df.isna().sum())
        return info


def find_adult_data(start_dir="."):
    start = Path(start_dir).resolve()
    direct = start / "adult.data"
    if direct.exists():
        return direct
    for p in start.rglob("adult.data"):
        if p.is_file():
            return p
    for name in ["adult.csv", "adult_data.csv"]:
        direct2 = start / name
        if direct2.exists():
            return direct2
        for p in start.rglob(name):
            if p.is_file():
                return p
    return None


def main():
    try:
        data_path = find_adult_data(".")
        if data_path is None:
            raise FileNotFoundError("未找到 adult.data")
        print("找到数据文件:", data_path)
        processor = AdultDataProcessor(data_path)
        raw_df = processor.load()
        clean_df = processor.clean(raw_df)
        processor.summarize(clean_df)
        clean_df.to_csv("processed_adult.csv", index=False)
        print("已保存: processed_adult.csv")
        return clean_df
    except FileNotFoundError as e:
        print("文件错误:", e)
    except DataValidationError as e:
        print("数据校验错误:", e)
    except Exception as e:
        print("未知错误:", e)


if __name__ == "__main__":
    main()
