from pathlib import Path
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Báo cáo Cuối kỳ Python Nâng cao")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# ==============================================================================
# NẠP SẴN DỮ LIỆU KHI KHỞI ĐỘNG SERVER (TỐI ƯU RAM CHO RENDER FREE)
# ==============================================================================
# 1. Dữ liệu chuyển động Brown
brown_df = pd.read_csv(BASE_DIR / "toa_do_brown.csv")

# 2. Dữ liệu cổ phiếu abc-28.csv
raw_stock = pd.read_csv(BASE_DIR / "abc-28.csv", header=None)
dates = pd.date_range(start="2025-01-01", periods=len(raw_stock), freq="D")
stock_df = pd.DataFrame({
    "date": dates.strftime("%Y-%m-%d"),
    "date_vn": dates.strftime("%d/%m/%Y"),
    "close": raw_stock[0].values,
    "open": raw_stock[1].values,
    "high": raw_stock.max(axis=1).values,
    "low": raw_stock.min(axis=1).values,
    "mean": raw_stock.mean(axis=1).values,
})

# 3. Dữ liệu sức khỏe & Huấn luyện 3 mô hình hồi quy tuyến tính
health_df = pd.read_csv(BASE_DIR / "health.csv")
y_chol = health_df["chol"]

model_age = LinearRegression().fit(health_df[["age"]], y_chol)
model_bmi = LinearRegression().fit(health_df[["bmi"]], y_chol)
model_both = LinearRegression().fit(health_df[["age", "bmi"]], y_chol)

pred_age = model_age.predict(health_df[["age"]])
pred_bmi = model_bmi.predict(health_df[["bmi"]])
pred_both = model_both.predict(health_df[["age", "bmi"]])

corr_matrix = health_df[["age", "bmi", "chol"]].corr().round(4)

HEALTH_SUMMARY = {
    "n_samples": int(len(health_df)),
    "corr": {
        "age_chol": float(corr_matrix.loc["age", "chol"]),
        "bmi_chol": float(corr_matrix.loc["bmi", "chol"]),
        "age_bmi": float(corr_matrix.loc["age", "bmi"]),
    },
    "models": [
        {
            "name": "TH1: chol = f(age)",
            "equation": f"chol = {model_age.intercept_:.4f} + {model_age.coef_[0]:.4f} × age",
            "r2": round(float(r2_score(y_chol, pred_age)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_chol, pred_age))), 4),
        },
        {
            "name": "TH2: chol = f(bmi)",
            "equation": f"chol = {model_bmi.intercept_:.4f} + {model_bmi.coef_[0]:.4f} × bmi",
            "r2": round(float(r2_score(y_chol, pred_bmi)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_chol, pred_bmi))), 4),
        },
        {
            "name": "TH3: chol = f(age, bmi)",
            "equation": f"chol = {model_both.intercept_:.4f} + {model_both.coef_[0]:.4f} × age + {model_both.coef_[1]:.4f} × bmi",
            "r2": round(float(r2_score(y_chol, pred_both)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_chol, pred_both))), 4),
        },
    ],
    "points": [
        {
            "age": float(r.age),
            "bmi": float(r.bmi),
            "chol": float(r.chol),
            "pred_both": round(float(p), 3),
        }
        for r, p in zip(health_df.itertuples(), pred_both)
    ],
}

# 4. Dữ liệu Tăng trưởng GDP & Lạm phát Việt Nam (1996-2024)
gdp_df = pd.read_csv(BASE_DIR / "vietnam_gdp_growth_1985_2024.csv").rename(
    columns={"Tang_truong_%": "gdp"}
)
inf_df = pd.read_csv(BASE_DIR / "vietnam_inflation_1996_2024.csv").rename(
    columns={"Lam_phat_%": "inf"}
)
macro_df = (
    gdp_df.merge(inf_df, on="Nam", how="inner")
    .sort_values("Nam")
    .reset_index(drop=True)
)
pearson_r = float(macro_df["gdp"].corr(macro_df["inf"], method="pearson"))

MACRO_SUMMARY = {
    "years": macro_df["Nam"].astype(int).tolist(),
    "gdp": macro_df["gdp"].round(2).tolist(),
    "inf": macro_df["inf"].round(2).tolist(),
    "pearson_r": round(pearson_r, 4),
    "stats": [
        {
            "metric": "Tăng trưởng GDP (%)",
            "mean": round(float(macro_df["gdp"].mean()), 2),
            "std": round(float(macro_df["gdp"].std()), 2),
            "median": round(float(macro_df["gdp"].median()), 2),
            "min": f"{macro_df['gdp'].min():.1f}% ({int(macro_df.loc[macro_df['gdp'].idxmin(), 'Nam'])})",
            "max": f"{macro_df['gdp'].max():.1f}% ({int(macro_df.loc[macro_df['gdp'].idxmax(), 'Nam'])})",
        },
        {
            "metric": "Lạm phát (%)",
            "mean": round(float(macro_df["inf"].mean()), 2),
            "std": round(float(macro_df["inf"].std()), 2),
            "median": round(float(macro_df["inf"].median()), 2),
            "min": f"{macro_df['inf'].min():.1f}% ({int(macro_df.loc[macro_df['inf'].idxmin(), 'Nam'])})",
            "max": f"{macro_df['inf'].max():.1f}% ({int(macro_df.loc[macro_df['inf'].idxmax(), 'Nam'])})",
        },
    ],
}


def classify_bmi(bmi_val: float):
    if bmi_val < 18.5:
        return "Underweight (Thiếu cân)", "Low (Thấp)", "#0284c7"
    if bmi_val < 25:
        return "Normal (Bình thường)", "Average (Trung bình)", "#16a34a"
    if bmi_val < 30:
        return "Overweight (Thừa cân)", "Mildly increased (Tăng nhẹ)", "#d97706"
    if bmi_val < 35:
        return "Obese class I (Béo phì độ I)", "Moderate (Trung bình - Cao)", "#ea580c"
    if bmi_val < 40:
        return "Obese class II (Béo phì độ II)", "Severe (Nghiêm trọng)", "#dc2626"
    return "Obese class III (Béo phì độ III)", "Very Severe (Rất nghiêm trọng)", "#991b1b"


# ==============================================================================
# CÁC ROUTE GIAO DIỆN & MEDIA
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/media/brown_3d.mp4")
async def get_brown_video():
    return FileResponse(BASE_DIR / "brown_3d.mp4", media_type="video/mp4")


@app.get("/media/quy_dao_cuoi.png")
async def get_brown_image():
    return FileResponse(BASE_DIR / "quy_dao_cuoi.png", media_type="image/png")


# ==============================================================================
# API CHO TỪNG TAB
# ==============================================================================
@app.get("/api/brown")
async def api_brown():
    last_t = brown_df["time_s"].max()
    last_rows = brown_df[brown_df["time_s"] == last_t].to_dict(orient="records")
    first_rows = brown_df[brown_df["time_s"] == 0.0].to_dict(orient="records")
    return {
        "n_particles": int(brown_df["particle_id"].nunique()),
        "total_frames": int(brown_df["time_s"].nunique()),
        "duration_s": round(float(last_t), 2),
        "initial_positions": first_rows,
        "final_positions": last_rows,
    }


@app.get("/api/stock")
async def api_stock(
    period: str = Query("ALL", pattern="^(ALL|Q1|Q2|Q3|Q4)$"),
    ma: int = Query(7, ge=1, le=30),
    tail: int = Query(8, ge=5, le=20),
):
    sub = stock_df.copy()
    if period == "Q1":
        sub = sub.iloc[0:90]
    elif period == "Q2":
        sub = sub.iloc[90:181]
    elif period == "Q3":
        sub = sub.iloc[181:273]
    elif period == "Q4":
        sub = sub.iloc[273:365]

    sub = sub.reset_index(drop=True)
    close_s = sub["close"]
    ma_s = close_s.rolling(window=ma, min_periods=1).mean()
    pct_s = close_s.pct_change().fillna(0.0) * 100.0

    # Mô phỏng 150 đường GBM gọn nhẹ để lấy dải 5% - 95%
    rng = np.random.default_rng(42)
    n = len(close_s)
    log_ret = np.log(close_s / close_s.shift(1)).dropna()
    sigma = float(log_ret.std()) if len(log_ret) > 0 else 0.0
    z = rng.normal(0, 1, size=(max(n - 1, 1), 150))
    log_paths = np.zeros((n, 150))
    log_paths[0, :] = np.log(close_s.iloc[0])
    for t in range(1, n):
        log_paths[t, :] = log_paths[t - 1, :] + (sigma * 0.5 * z[t - 1, :])
    paths = np.exp(log_paths)
    p05 = np.percentile(paths, 5, axis=1)
    p95 = np.percentile(paths, 95, axis=1)

    idx_max = int(close_s.idxmax())
    idx_min = int(close_s.idxmin())
    gia_dau = float(close_s.iloc[0])
    gia_cuoi = float(close_s.iloc[-1])
    pct_ky = ((gia_cuoi - gia_dau) / gia_dau) * 100.0
    daily_pct = close_s.pct_change().dropna() * 100.0

    return {
        "kpi": {
            "start_val": round(gia_dau, 0),
            "start_date": sub["date_vn"].iloc[0],
            "end_val": round(gia_cuoi, 0),
            "end_date": sub["date_vn"].iloc[-1],
            "pct_change": round(pct_ky, 2),
            "max_val": round(float(close_s.iloc[idx_max]), 0),
            "max_date": sub["date_vn"].iloc[idx_max],
            "min_val": round(float(close_s.iloc[idx_min]), 0),
            "min_date": sub["date_vn"].iloc[idx_min],
            "volatility": round(float(daily_pct.std()) if len(daily_pct) else 0.0, 2),
            "up_days": int((daily_pct > 0).sum()),
            "down_days": int((daily_pct <= 0).sum()),
            "total_days": int(len(sub)),
        },
        "chart": {
            "labels": sub["date_vn"].tolist(),
            "close": close_s.round(2).tolist(),
            "high": sub["high"].round(2).tolist(),
            "low": sub["low"].round(2).tolist(),
            "ma": ma_s.round(2).tolist(),
            "p05": np.round(p05, 2).tolist(),
            "p95": np.round(p95, 2).tolist(),
            "pct_daily": pct_s.round(2).tolist(),
        },
        "table": sub.tail(tail)[
            ["date_vn", "close", "open", "high", "low", "mean"]
        ].round(0).to_dict(orient="records"),
    }


@app.get("/api/health")
async def api_health():
    return HEALTH_SUMMARY


@app.get("/api/predict_chol")
async def api_predict_chol(
    height_cm: float = Query(170.0, gt=50, le=250),
    weight_kg: float = Query(65.0, gt=20, le=250),
    age: int = Query(40, ge=18, le=100),
):
    h_m = height_cm / 100.0
    bmi_val = weight_kg / (h_m ** 2)
    category, risk, color = classify_bmi(bmi_val)
    input_df = pd.DataFrame({"age": [age], "bmi": [bmi_val]})
    chol_pred = float(model_both.predict(input_df)[0])
    return {
        "bmi": round(bmi_val, 2),
        "category": category,
        "risk": risk,
        "color": color,
        "chol_pred": round(chol_pred, 3),
    }


@app.get("/api/macro")
async def api_macro():
    return MACRO_SUMMARY