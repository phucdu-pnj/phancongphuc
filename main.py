import csv
from pathlib import Path
import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Báo cáo Cuối kỳ Python Nâng cao")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ==============================================================================
# HÀM HỖ TRỢ ĐỌC CSV & HỒI QUY TUYẾN TÍNH THUẦN NUMPY (TIẾT KIỆM RAM RENDER)
# ==============================================================================
def read_csv_dicts(path: Path):
    with open(path, mode="r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ols_fit(X_cols: list[np.ndarray], y: np.ndarray):
    """Hồi quy tuyến tính OLS cho ra hệ số giống hệt sklearn LinearRegression."""
    X = np.column_stack([np.ones(len(y))] + X_cols)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ beta
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    return beta, y_pred, round(r2, 4), round(rmse, 4)


# 1. Nạp dữ liệu chuyển động Brown
brown_rows = read_csv_dicts(BASE_DIR / "toa_do_brown.csv")
BROWN_DATA = {
    "n_particles": len({int(float(r["particle_id"])) for r in brown_rows}),
    "total_frames": len({float(r["time_s"]) for r in brown_rows}),
    "duration_s": round(max(float(r["time_s"]) for r in brown_rows), 2),
    "initial_positions": [
        {
            "particle_id": int(float(r["particle_id"])),
            "x": float(r["x"]),
            "y": float(r["y"]),
            "z": float(r["z"]),
        }
        for r in brown_rows
        if float(r["time_s"]) == 0.0
    ],
    "final_positions": [
        {
            "particle_id": int(float(r["particle_id"])),
            "x": float(r["x"]),
            "y": float(r["y"]),
            "z": float(r["z"]),
        }
        for r in brown_rows
        if float(r["time_s"]) == max(float(x["time_s"]) for x in brown_rows)
    ],
}

# 2. Nạp dữ liệu cổ phiếu abc-28.csv (365 ngày năm 2025)
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
DATES_VN = [
    f"{d:02d}/{m:02d}/2025"
    for m, days in enumerate(MONTH_DAYS, start=1)
    for d in range(1, days + 1)
]

stock_rows = []
with open(BASE_DIR / "abc-28.csv", mode="r", encoding="utf-8-sig") as f:
    for idx, row in enumerate(csv.reader(f)):
        if not row:
            continue
        vals = [float(v) for v in row]
        stock_rows.append({
            "date_vn": DATES_VN[idx],
            "close": vals[0],
            "open": vals[1],
            "high": max(vals),
            "low": min(vals),
            "mean": sum(vals) / len(vals),
        })

# 3. Nạp dữ liệu sức khỏe & tính 3 mô hình hồi quy
health_rows = read_csv_dicts(BASE_DIR / "health.csv")
age_arr = np.array([float(r["age"]) for r in health_rows])
bmi_arr = np.array([float(r["bmi"]) for r in health_rows])
chol_arr = np.array([float(r["chol"]) for r in health_rows])

b_age, pred_age, r2_age, rmse_age = ols_fit([age_arr], chol_arr)
b_bmi, pred_bmi, r2_bmi, rmse_bmi = ols_fit([bmi_arr], chol_arr)
b_both, pred_both, r2_both, rmse_both = ols_fit([age_arr, bmi_arr], chol_arr)

HEALTH_SUMMARY = {
    "n_samples": len(health_rows),
    "corr": {
        "age_chol": round(float(np.corrcoef(age_arr, chol_arr)[0, 1]), 4),
        "bmi_chol": round(float(np.corrcoef(bmi_arr, chol_arr)[0, 1]), 4),
        "age_bmi": round(float(np.corrcoef(age_arr, bmi_arr)[0, 1]), 4),
    },
    "models": [
        {
            "name": "TH1: chol = f(age)",
            "equation": f"chol = {b_age[0]:.4f} + {b_age[1]:.4f} × age",
            "r2": r2_age,
            "rmse": rmse_age,
        },
        {
            "name": "TH2: chol = f(bmi)",
            "equation": f"chol = {b_bmi[0]:.4f} + {b_bmi[1]:.4f} × bmi",
            "r2": r2_bmi,
            "rmse": rmse_bmi,
        },
        {
            "name": "TH3: chol = f(age, bmi)",
            "equation": f"chol = {b_both[0]:.4f} + {b_both[1]:.4f} × age + {b_both[2]:.4f} × bmi",
            "r2": r2_both,
            "rmse": rmse_both,
        },
    ],
    "points": [
        {
            "age": float(age_arr[i]),
            "bmi": float(bmi_arr[i]),
            "chol": float(chol_arr[i]),
            "pred_both": round(float(pred_both[i]), 3),
        }
        for i in range(len(health_rows))
    ],
}

# 4. Nạp dữ liệu GDP & Lạm phát (1996 - 2024)
gdp_map = {
    int(r["Nam"]): float(r["Tang_truong_%"])
    for r in read_csv_dicts(BASE_DIR / "vietnam_gdp_growth_1985_2024.csv")
}
inf_map = {
    int(r["Nam"]): float(r["Lam_phat_%"])
    for r in read_csv_dicts(BASE_DIR / "vietnam_inflation_1996_2024.csv")
}
common_years = sorted(set(gdp_map.keys()) & set(inf_map.keys()))
gdp_vals = np.array([gdp_map[y] for y in common_years])
inf_vals = np.array([inf_map[y] for y in common_years])


def summarize_macro(label: str, arr: np.ndarray, years: list[int]):
    idx_min = int(np.argmin(arr))
    idx_max = int(np.argmax(arr))
    return {
        "metric": label,
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr, ddof=1)), 2),
        "median": round(float(np.median(arr)), 2),
        "min": f"{arr[idx_min]:.1f}% ({years[idx_min]})",
        "max": f"{arr[idx_max]:.1f}% ({years[idx_max]})",
    }


MACRO_SUMMARY = {
    "years": common_years,
    "gdp": [round(float(v), 2) for v in gdp_vals],
    "inf": [round(float(v), 2) for v in inf_vals],
    "pearson_r": round(float(np.corrcoef(gdp_vals, inf_vals)[0, 1]), 4),
    "stats": [
        summarize_macro("Tăng trưởng GDP (%)", gdp_vals, common_years),
        summarize_macro("Lạm phát (%)", inf_vals, common_years),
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
# CÁC ROUTE GIAO DIỆN & API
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


@app.get("/api/brown")
async def api_brown():
    return BROWN_DATA


@app.get("/api/stock")
async def api_stock(
    start_idx: int = Query(0, ge=0, le=364),
    end_idx: int = Query(364, ge=0, le=364),
    ma: int = Query(7, ge=1, le=30),
    tail: int = Query(8, ge=5, le=20),
):
    if start_idx > end_idx:
        start_idx, end_idx = end_idx, start_idx

    sub = stock_rows[start_idx : end_idx + 1]
    close_arr = np.array([r["close"] for r in sub])
    n = len(close_arr)

    ma_arr = np.array([
        np.mean(close_arr[max(0, i - ma + 1) : i + 1]) for i in range(n)
    ])
    pct_arr = np.zeros(n)
    if n > 1:
        pct_arr[1:] = ((close_arr[1:] - close_arr[:-1]) / close_arr[:-1]) * 100.0

    # Mô phỏng 150 kịch bản GBM để tính dải 5-95% và 1 đường mô phỏng mẫu
    if n >= 2:
        rng = np.random.default_rng(42)
        log_ret = np.log(close_arr[1:] / close_arr[:-1])
        sigma = float(np.std(log_ret, ddof=1)) if len(log_ret) > 1 else 0.0
        z = rng.normal(0.0, 1.0, size=(n - 1, 150))
        log_paths = np.zeros((n, 150))
        log_paths[0, :] = np.log(close_arr[0])
        for t in range(1, n):
            log_paths[t, :] = log_paths[t - 1, :] + (sigma * 0.5 * z[t - 1, :])
        paths = np.exp(log_paths)
        p05 = np.percentile(paths, 5, axis=1)
        p95 = np.percentile(paths, 95, axis=1)
        sample_path = paths[:, 1]
    else:
        p05 = p95 = sample_path = close_arr

    idx_max = int(np.argmax(close_arr))
    idx_min = int(np.argmin(close_arr))
    gia_dau = float(close_arr[0])
    gia_cuoi = float(close_arr[-1])
    pct_ky = ((gia_cuoi - gia_dau) / gia_dau) * 100.0
    daily_changes = pct_arr[1:] if n > 1 else np.array([0.0])

    return {
        "all_dates": DATES_VN,
        "kpi": {
            "start_val": round(gia_dau, 0),
            "start_date": sub[0]["date_vn"],
            "end_val": round(gia_cuoi, 0),
            "end_date": sub[-1]["date_vn"],
            "pct_change": round(pct_ky, 2),
            "max_val": round(float(close_arr[idx_max]), 0),
            "max_date": sub[idx_max]["date_vn"],
            "min_val": round(float(close_arr[idx_min]), 0),
            "min_date": sub[idx_min]["date_vn"],
            "volatility": round(float(np.std(daily_changes, ddof=1)) if len(daily_changes) > 1 else 0.0, 2),
            "up_days": int(np.sum(daily_changes > 0)),
            "down_days": int(np.sum(daily_changes <= 0)),
            "total_days": n,
        },
        "chart": {
            "labels": [r["date_vn"] for r in sub],
            "close": [round(r["close"], 2) for r in sub],
            "high": [round(r["high"], 2) for r in sub],
            "low": [round(r["low"], 2) for r in sub],
            "ma": np.round(ma_arr, 2).tolist(),
            "p05": np.round(p05, 2).tolist(),
            "p95": np.round(p95, 2).tolist(),
            "sample_path": np.round(sample_path, 2).tolist(),
            "pct_daily": np.round(pct_arr, 2).tolist(),
        },
        "table": [
            {
                "date_vn": r["date_vn"],
                "close": round(r["close"], 0),
                "open": round(r["open"], 0),
                "high": round(r["high"], 0),
                "low": round(r["low"], 0),
                "mean": round(r["mean"], 0),
            }
            for r in sub[-tail:]
        ],
        "full_filtered": [
            {
                "Ngay": r["date_vn"],
                "Gia_dong_cua": round(r["close"], 2),
                "Gia_mo_cua": round(r["open"], 2),
                "Gia_cao_nhat": round(r["high"], 2),
                "Gia_thap_nhat": round(r["low"], 2),
                "Gia_trung_binh": round(r["mean"], 2),
            }
            for r in sub
        ],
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
    chol_pred = float(b_both[0] + b_both[1] * age + b_both[2] * bmi_val)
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
