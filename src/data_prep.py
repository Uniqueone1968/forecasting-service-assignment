import pandas as pd
import numpy as np

try:
    import holidays
except ImportError:
    holidays = None


class TimeSeriesPreprocessor:
    def __init__(self, date_col="Date", target_col="Total", group_col="State", holiday_country="IN"):
        self.date_col = date_col
        self.target_col = target_col
        self.group_col = group_col
        self.holiday_country = holiday_country

    def _holiday_flag(self, dates: pd.Series) -> pd.Series:
        if holidays is None:
            return pd.Series(0, index=dates.index, dtype="int64")

        years = sorted(pd.Series(dates.dt.year.dropna().unique()).astype(int).tolist())
        if not years:
            return pd.Series(0, index=dates.index, dtype="int64")

        try:
            holiday_calendar = holidays.country_holidays(self.holiday_country, years=years)
        except Exception:
            return pd.Series(0, index=dates.index, dtype="int64")

        return dates.dt.date.map(lambda d: int(d in holiday_calendar)).astype("int64")

    def handle_missing_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        df[self.date_col] = pd.to_datetime(df[self.date_col], dayfirst=True, errors="coerce")
        df[self.target_col] = pd.to_numeric(df[self.target_col], errors="coerce")
        df = df.dropna(subset=[self.date_col, self.group_col]).copy()

        df[self.group_col] = df[self.group_col].astype(str).str.strip()
        df = df.sort_values([self.group_col, self.date_col]).reset_index(drop=True)

        all_dates = pd.date_range(df[self.date_col].min(), df[self.date_col].max(), freq="D")

        categorical_cols = [
            c for c in df.columns
            if c not in [self.date_col, self.target_col, self.group_col]
            and df[c].dtype.name in ("object", "string", "category")
        ]

        frames = []
        for group_name, grp in df.groupby(self.group_col, sort=False):
            grp = grp.sort_values(self.date_col).set_index(self.date_col)
            grp = grp.reindex(all_dates)
            grp.index.name = self.date_col
            grp[self.group_col] = group_name

            for col in categorical_cols:
                grp[col] = grp[col].ffill().bfill()

            grp[self.target_col] = grp[self.target_col].interpolate(method="time").ffill().bfill()
            grp = grp.reset_index()

            frames.append(grp)

        out = pd.concat(frames, ignore_index=True)
        out = out.sort_values([self.group_col, self.date_col]).reset_index(drop=True)
        return out

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col], dayfirst=True, errors="coerce")
        df = df.sort_values([self.group_col, self.date_col]).reset_index(drop=True)

        df["day_of_week"] = df[self.date_col].dt.dayofweek
        df["month"] = df[self.date_col].dt.month
        df["holiday_flag"] = self._holiday_flag(df[self.date_col])

        for lag in [1, 7, 30]:
            df[f"lag_{lag}"] = df.groupby(self.group_col)[self.target_col].shift(lag)

        shifted = df.groupby(self.group_col)[self.target_col].shift(1)
        for window in [7, 30]:
            df[f"rolling_mean_{window}"] = (
                shifted.groupby(df[self.group_col])
                .transform(lambda s: s.rolling(window=window, min_periods=window).mean())
            )
            df[f"rolling_std_{window}"] = (
                shifted.groupby(df[self.group_col])
                .transform(lambda s: s.rolling(window=window, min_periods=window).std())
            )

        required_cols = [
            "lag_1", "lag_7", "lag_30",
            "rolling_mean_7", "rolling_std_7",
            "rolling_mean_30", "rolling_std_30",
        ]
        df = df.dropna(subset=required_cols).reset_index(drop=True)
        return df

    def get_train_val_split(self, df: pd.DataFrame, test_weeks: int = 8):
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col], errors="coerce")

        cutoff_date = df[self.date_col].max() - pd.Timedelta(days=test_weeks * 7)
        train_df = df[df[self.date_col] <= cutoff_date].copy()
        val_df = df[df[self.date_col] > cutoff_date].copy()

        return train_df, val_df