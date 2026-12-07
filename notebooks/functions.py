import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

CANDIDATE_MODELS = ["Drift", "Holt", "ARIMA(1,1,1)"]


def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Очистка от отмен, неположительных цен и количеств, расчет выручки."""
    df_clean = df_raw.copy()
    df_clean["StockCode"] = df_clean["StockCode"].astype(str)
    df_clean = df_clean[
        (~df_clean["InvoiceNo"].astype(str).str.startswith("C")) &
        (df_clean["Quantity"] > 0) &
        (df_clean["UnitPrice"] > 0)
    ].copy()
    df_clean["Revenue"] = df_clean["Quantity"] * df_clean["UnitPrice"]
    df_clean["CustomerID"] = df_clean["CustomerID"].fillna(-1)
    df_clean["Description"] = df_clean["Description"].fillna("No description")
    return df_clean


def assign_category(desc: str) -> str:
    """Однозначное отнесение товара к одной из 4 категорий по Description."""
    d = str(desc).upper()
    if any(k in d for k in ("BAG", "POUCH", "PURSE", "BOX", "STORAGE", "TIN", "CASES", "BASKET")):
        return "Bags_Storage"
    if any(k in d for k in ("CAKE", "MUG", "CUP", "PLATE", "BOWL", "JAR", "TEA", "LUNCH", "BOTTLE", "CUTLERY", "PANTRY", "TIER", "COFFEE")):
        return "Kitchen_Dining"
    if any(k in d for k in ("LIGHT", "LANTERN", "CANDLE", "HOLDER", "HANGING", "DOORMAT", "SIGN", "FRAME", "CLOCK", "WALL", "WICKER", "BUNTING", "CUSHION")):
        return "Home_Decor"
    return "Other"


def build_hierarchy(
    df_clean: pd.DataFrame,
    freq: str = "W",
    metric: str = "Revenue",
    trim_incomplete_weeks: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Построение 3-уровневой иерархии:
    Total -> Region (UK / EU_Top / Other_Countries) -> Region_Category.
    Возвращает таблицу рядов, матрицу суммирования S и словарь уровней.
    """
    df = df_clean.copy()
    eu_top = {"Netherlands", "EIRE", "Germany", "France"}

    df["Region"] = np.where(
        df["Country"] == "United Kingdom", "UK",
        np.where(df["Country"].isin(eu_top), "EU_Top", "Other_Countries")
    )
    df["Category"] = df["Description"].map(assign_category)
    df["BottomNode"] = df["Region"] + "_" + df["Category"]

    regions = ["UK", "EU_Top", "Other_Countries"]
    categories = ["Bags_Storage", "Kitchen_Dining", "Home_Decor", "Other"]
    bottom_cols = [f"{r}_{c}" for r in regions for c in categories]

    indexed = df.set_index("InvoiceDate").sort_index()
    full_idx = indexed[metric].resample(freq).sum().index
    bottom_df = pd.DataFrame(0.0, index=full_idx, columns=bottom_cols)

    for col in bottom_cols:
        sub = indexed.loc[indexed["BottomNode"] == col, metric]
        bottom_df[col] = sub.resample(freq).sum().reindex(full_idx, fill_value=0.0)

    hier_df = pd.DataFrame(index=full_idx)
    hier_df["Total"] = bottom_df.sum(axis=1)
    for r in regions:
        hier_df[r] = bottom_df[[f"{r}_{c}" for c in categories]].sum(axis=1)
    hier_df[bottom_cols] = bottom_df[bottom_cols]

    if trim_incomplete_weeks and freq.upper() in {"W", "W-SUN"} and len(hier_df) > 2:
        min_date = indexed.index.min().normalize()
        max_date = indexed.index.max().normalize()
        week_ends = pd.DatetimeIndex(hier_df.index)
        week_starts = week_ends - pd.Timedelta(days=6)
        complete = (week_starts >= min_date) & (week_ends <= max_date)
        if complete.any():
            hier_df = hier_df.loc[complete].copy()

    all_nodes = list(hier_df.columns)
    S_df = pd.DataFrame(0.0, index=all_nodes, columns=bottom_cols)
    S_df.loc["Total", :] = 1.0
    for r in regions:
        S_df.loc[r, [f"{r}_{c}" for c in categories]] = 1.0
    for col in bottom_cols:
        S_df.loc[col, col] = 1.0

    levels = {
        "Total": ["Total"],
        "Region": regions,
        "Category": bottom_cols,
    }
    return hier_df, S_df, levels


def check_coherence(df: pd.DataFrame, S_df: pd.DataFrame, tol: float = 1e-6) -> pd.DataFrame:
    """Проверка выполнения условия согласованности y_t = S @ b_t для всех узлов."""
    bottom_cols = list(S_df.columns)
    reconstructed = pd.DataFrame(
        df[bottom_cols].to_numpy(dtype=float) @ S_df.to_numpy(dtype=float).T,
        index=df.index,
        columns=S_df.index,
    )
    diff = (df[S_df.index].astype(float) - reconstructed).abs()
    return pd.DataFrame({
        "Max abs diff": diff.max(axis=0).round(6),
        "Mean abs diff": diff.mean(axis=0).round(6),
        "Согласован": diff.max(axis=0) <= tol,
    })


def temporal_split_df(df: pd.DataFrame, test_size: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Строгое временное разделение таблицы рядов на train и test."""
    df_sorted = df.sort_index()
    return df_sorted.iloc[:-test_size].copy(), df_sorted.iloc[-test_size:].copy()


def forecast_node_model(
    train: pd.Series,
    horizon: int,
    model_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Обучение базовой модели на train. Возвращает (прогноз на horizon, fitted на train)."""
    y = pd.Series(train, copy=True).astype(float).fillna(0.0)
    vals = y.to_numpy(dtype=float)
    n = len(vals)

    if model_name == "Drift":
        slope = (vals[-1] - vals[0]) / max(n - 1, 1)
        future = vals[-1] + slope * np.arange(1, horizon + 1)
        fitted = np.empty(n, dtype=float)
        fitted[0] = vals[0]
        for t in range(1, n):
            local_slope = (vals[t - 1] - vals[0]) / (t - 1) if t > 1 else 0.0
            fitted[t] = vals[t - 1] + local_slope

    elif model_name == "Holt":
        fit = ExponentialSmoothing(
            y,
            trend="add",
            seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True)
        future = np.asarray(fit.forecast(horizon), dtype=float)
        fitted = np.asarray(fit.fittedvalues, dtype=float)

    elif model_name == "ARIMA(1,1,1)":
        fit = SARIMAX(
            y,
            order=(1, 1, 1),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=100)
        future = np.asarray(fit.forecast(steps=horizon), dtype=float)
        fitted = np.asarray(fit.fittedvalues, dtype=float)

    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    future = np.clip(np.nan_to_num(future, nan=vals[-1]), 0.0, None)
    fitted = np.nan_to_num(fitted, nan=vals[0])
    return future, fitted


def select_best_model_expanding(
    train: pd.Series,
    horizon: int,
    candidates: list[str] = CANDIDATE_MODELS,
    min_train_size: int = 24,
    max_folds: int = 4,
) -> tuple[str, float, int]:
    """Выбор лучшей модели по Expanding Window валидации (WAPE) строго внутри train."""
    n = len(train)
    cv_h = min(horizon, max(1, n // 3))
    step = max(1, cv_h // 2)
    origins = list(range(min(min_train_size, n - cv_h), n - cv_h + 1, step))
    if not origins or origins[-1] != n - cv_h:
        origins.append(n - cv_h)
    origins = sorted(set(o for o in origins if o >= 8 and o + cv_h <= n))[-max_folds:]

    scores = {}
    for name in candidates:
        fold_wapes = []
        for origin in origins:
            f_train = train.iloc[:origin]
            f_true = train.iloc[origin:origin + cv_h].to_numpy(dtype=float)
            try:
                f_pred, _ = forecast_node_model(f_train, cv_h, name)
                denom = np.sum(np.abs(f_true))
                if denom > 1e-12 and np.isfinite(f_pred).all():
                    fold_wapes.append(np.sum(np.abs(f_true - f_pred)) / denom * 100.0)
            except Exception:
                continue
        if fold_wapes:
            scores[name] = float(np.mean(fold_wapes))

    best = min(scores, key=scores.get) if scores else "Holt"
    return best, scores.get(best, np.nan), len(origins)


def build_base_forecasts(
    train_df: pd.DataFrame,
    test_index: pd.DatetimeIndex,
    model_type: str = "AUTO",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Независимое прогнозирование всех узлов иерархии.
    При model_type='AUTO' для каждого узла выбирается лучшая модель
    (Drift / Holt / ARIMA(1,1,1)) через Expanding Window внутри train.
    """
    horizon = len(test_index)
    preds_df = pd.DataFrame(index=test_index, columns=train_df.columns, dtype=float)
    resids_df = pd.DataFrame(index=train_df.index, columns=train_df.columns, dtype=float)
    selections = []

    for col in train_df.columns:
        s = train_df[col]
        if model_type == "AUTO":
            chosen, cv_wape, n_folds = select_best_model_expanding(s, horizon)
        else:
            chosen, cv_wape, n_folds = model_type, np.nan, 0

        preds, fitted = forecast_node_model(s, horizon, chosen)
        preds_df[col] = preds
        resids_df[col] = s.to_numpy(dtype=float) - fitted
        selections.append({
            "Узел": col,
            "Выбранная модель": chosen,
            "CV WAPE (%)": round(cv_wape, 2) if np.isfinite(cv_wape) else np.nan,
            "Число фолдов": n_folds,
        })

    selection_df = pd.DataFrame(selections).set_index("Узел")
    return preds_df, resids_df, selection_df


class HierarchicalReconciler:
    """Класс согласования иерархических прогнозов (Bottom-Up, Top-Down, Middle-Out, OLS, WLS, MinT)."""

    def __init__(self, S_df: pd.DataFrame, levels: dict[str, list[str]]):
        self.S_df = S_df.copy()
        self.S = S_df.to_numpy(dtype=float)
        self.all_nodes = list(S_df.index)
        self.bottom_nodes = list(S_df.columns)
        self.levels = levels

    def _to_df(self, b_tilde: np.ndarray, index: pd.Index) -> pd.DataFrame:
        return pd.DataFrame(b_tilde @ self.S.T, index=index, columns=self.all_nodes)

    def bottom_up(self, base_preds: pd.DataFrame) -> pd.DataFrame:
        """Суммирование прогнозов нижнего уровня: y_tilde = S @ b_hat."""
        b_hat = base_preds[self.bottom_nodes].to_numpy(dtype=float)
        return self._to_df(b_hat, base_preds.index)

    def top_down(self, base_preds: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
        """Распределение прогноза Total по средним историческим долям на train."""
        total = train_df["Total"].sum()
        if total > 0:
            props = (train_df[self.bottom_nodes].sum(axis=0) / total).to_numpy(dtype=float)
        else:
            props = np.full(len(self.bottom_nodes), 1 / len(self.bottom_nodes))
        total_hat = base_preds["Total"].to_numpy(dtype=float)[:, None]
        return self._to_df(total_hat * props[None, :], base_preds.index)

    def middle_out(self, base_preds: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Прогнозирование со среднего уровня (Region):
        вверх до Total - суммированием, вниз до Category - по историческим долям внутри региона.
        """
        b_tilde = np.zeros((len(base_preds), len(self.bottom_nodes)), dtype=float)
        for region in self.levels["Region"]:
            child_cols = [c for c in self.bottom_nodes if c.startswith(f"{region}_")]
            child_idx = [self.bottom_nodes.index(c) for c in child_cols]
            region_total = train_df[region].sum()
            if region_total > 0:
                props = (train_df[child_cols].sum(axis=0) / region_total).to_numpy(dtype=float)
            else:
                props = np.full(len(child_cols), 1 / len(child_cols))
            reg_hat = base_preds[region].to_numpy(dtype=float)[:, None]
            b_tilde[:, child_idx] = reg_hat * props[None, :]
        return self._to_df(b_tilde, base_preds.index)

    def ols(self, base_preds: pd.DataFrame) -> pd.DataFrame:
        """OLS: b_tilde = (S^T S)^(-1) S^T y_hat."""
        y_hat = base_preds[self.all_nodes].to_numpy(dtype=float)
        P = np.linalg.pinv(self.S.T @ self.S) @ self.S.T
        return self._to_df(y_hat @ P.T, base_preds.index)

    def wls(self, base_preds: pd.DataFrame, train_resids: pd.DataFrame) -> pd.DataFrame:
        """WLS: веса обратно пропорциональны дисперсии ошибок на train."""
        y_hat = base_preds[self.all_nodes].to_numpy(dtype=float)
        variances = np.clip(train_resids[self.all_nodes].var(axis=0, ddof=1).to_numpy(dtype=float), 1e-6, None)
        W_inv = np.diag(1.0 / variances)
        P = np.linalg.pinv(self.S.T @ W_inv @ self.S) @ self.S.T @ W_inv
        return self._to_df(y_hat @ P.T, base_preds.index)

    def mint(self, base_preds: pd.DataFrame, train_resids: pd.DataFrame) -> pd.DataFrame:
        """MinT: W = Cov(e) - ковариационная матрица ошибок на train."""
        y_hat = base_preds[self.all_nodes].to_numpy(dtype=float)
        W = np.cov(train_resids[self.all_nodes].to_numpy(dtype=float), rowvar=False)
        W_inv = np.linalg.pinv(W, rcond=1e-8)
        P = np.linalg.pinv(self.S.T @ W_inv @ self.S) @ self.S.T @ W_inv
        return self._to_df(y_hat @ P.T, base_preds.index)

    def reconcile_all(
        self,
        base_preds: pd.DataFrame,
        train_df: pd.DataFrame,
        train_resids: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        return {
            "Base (несоглас.)": base_preds[self.all_nodes].copy(),
            "Bottom-Up": self.bottom_up(base_preds),
            "Top-Down": self.top_down(base_preds, train_df),
            "Middle-Out": self.middle_out(base_preds, train_df),
            "OLS": self.ols(base_preds),
            "WLS": self.wls(base_preds, train_resids),
            "MinT": self.mint(base_preds, train_resids),
        }


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> dict:
    """Расчет метрик MAE, RMSE, WAPE (%), MASE, ME."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    y_tr = np.asarray(y_train, dtype=float)

    mae = np.mean(np.abs(y_t - y_p))
    rmse = np.sqrt(np.mean((y_t - y_p) ** 2))
    me = np.mean(y_t - y_p)
    denom = np.sum(np.abs(y_t))
    wape = (np.sum(np.abs(y_t - y_p)) / denom * 100.0) if denom != 0 else np.nan
    naive_scale = np.mean(np.abs(np.diff(y_tr)))
    mase = mae / naive_scale if naive_scale != 0 else np.nan

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "WAPE (%)": round(wape, 2),
        "MASE": round(mase, 3),
        "ME": round(me, 2)
    }


def evaluate_reconciliation(
    reconciled_dict: dict[str, pd.DataFrame],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    levels: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Оценка качества по каждому узлу и агрегированно по уровням иерархии."""
    node_to_level = {node: lvl for lvl, nodes in levels.items() for node in nodes}
    rows = []

    for method, pred_df in reconciled_dict.items():
        for node in test_df.columns:
            m = calculate_metrics(test_df[node].values, pred_df[node].values, train_df[node].values)
            rows.append({"Метод": method, "Уровень": node_to_level[node], "Узел": node, **m})

    detailed_df = pd.DataFrame(rows)
    level_summary = (
        detailed_df.groupby(["Уровень", "Метод"], sort=False)[["MAE", "RMSE", "WAPE (%)", "MASE"]]
        .mean()
        .round(2)
        .reset_index()
    )
    return detailed_df, level_summary


def plot_hierarchy_forecasts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    reconciled_dict: dict[str, pd.DataFrame],
    nodes_to_plot: list[str],
    tail_train: int = 16,
    methods_to_plot: list[str] | None = None,
) -> None:
    """Графики фактических, базовых и согласованных прогнозов по выбранным узлам."""
    methods = methods_to_plot or list(reconciled_dict.keys())
    n = len(nodes_to_plot)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3.8 * n), sharex=True, squeeze=False)
    axes = axes.ravel()

    colors = {
        "Base (несоглас.)": "gray",
        "Bottom-Up": "steelblue",
        "Top-Down": "darkorange",
        "Middle-Out": "mediumpurple",
        "OLS": "forestgreen",
        "WLS": "crimson",
        "MinT": "saddlebrown",
    }

    for ax, node in zip(axes, nodes_to_plot):
        tr = train_df[node].iloc[-tail_train:]
        te = test_df[node]
        ax.plot(tr.index, tr.values, color="silver", linewidth=1.8, label="Train (факт)")
        ax.plot(te.index, te.values, color="black", linewidth=2.2, marker="o", markersize=4, label="Test (факт)")

        for method in methods:
            if method not in reconciled_dict:
                continue
            ls = ":" if "Base" in method else "--"
            ax.plot(
                reconciled_dict[method].index,
                reconciled_dict[method][node].values,
                linestyle=ls,
                linewidth=1.7,
                color=colors.get(method),
                label=method,
            )

        ax.axvline(te.index[0], color="black", linestyle=":", alpha=0.5)
        ax.set_title(f"Узел: {node}")
        ax.set_ylabel("Выручка (GBP)")
        ax.legend(loc="upper left", ncol=4, fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Дата")
    plt.tight_layout()
    plt.show()


def plot_level_metrics(level_summary: pd.DataFrame, metric: str = "WAPE (%)") -> None:
    """Столбчатая диаграмма сравнения методов согласования по уровням иерархии."""
    pivot = level_summary.pivot(index="Уровень", columns="Метод", values=metric)
    order = [lvl for lvl in ["Total", "Region", "Category"] if lvl in pivot.index]
    pivot = pivot.loc[order]

    ax = pivot.plot(kind="bar", figsize=(12, 5), width=0.78)
    ax.set_title(f"Сравнение методов согласования по уровням ({metric})")
    ax.set_xlabel("Уровень иерархии")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Метод", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()