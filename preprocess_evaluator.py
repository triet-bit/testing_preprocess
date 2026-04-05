"""
APTOS Preprocessing Quality Evaluator
=====================================
Đánh giá chất lượng ảnh sau tiền xử lý bằng proxy metrics:
  - Entropy         : lượng thông tin/chi tiết trong ảnh
  - Michelson Contrast : độ tương phản toàn cục
  - Local Contrast  : độ tương phản cục bộ (std của Laplacian)
  - SSIM vs original: mức độ bảo toàn cấu trúc so ảnh gốc
  - Vessel Score    : proxy cho mức độ nổi bật mạch máu (Frangi-like)

Usage:
    python preprocess_evaluator.py --data_dir /path/to/aptos/images --n_samples 100
    python preprocess_evaluator.py --data_dir /path/to/aptos/images --n_samples 100 --save_csv results.csv
"""

import cv2
import numpy as np
import os
import argparse
import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

try:
    from skimage.metrics import structural_similarity as ssim
    from skimage.filters import frangi
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    print("[WARN] scikit-image not found. SSIM và Vessel Score sẽ bị skip.")
    print("       Cài bằng: pip install scikit-image")

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


# ─────────────────────────────────────────────
# 1. PREPROCESSING PIPELINES
# ─────────────────────────────────────────────

def crop_roi(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Cắt ROI: loại bỏ viền đen quanh ảnh đáy mắt."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    mask = gray > tol
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return img
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = img[rmin:rmax+1, cmin:cmax+1]
    return cropped


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0,
                tile_grid_size: int = 8) -> np.ndarray:
    """CLAHE trên kênh L của không gian LAB."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit,
                             tileGridSize=(tile_grid_size, tile_grid_size))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def apply_ben(img: np.ndarray, sigma_x: float = 10.0) -> np.ndarray:
    """Ben Graham preprocessing: high-frequency detail enhancement."""
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma_x)
    ben = cv2.addWeighted(img, 4, blur, -4, 128)
    # Mask circular ROI để tránh artifact viền
    h, w = ben.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    r = int(min(h, w) * 0.45)
    cx, cy = w // 2, h // 2
    cv2.circle(mask, (cx, cy), r, 255, -1)
    mask_3ch = cv2.merge([mask, mask, mask])
    result = np.where(mask_3ch > 0, ben, 128)
    return result.astype(np.uint8)


def apply_imgtype(img: np.ndarray) -> np.ndarray:
    """Image type normalization: chuẩn hóa brightness toàn cục."""
    img_float = img.astype(np.float32)
    mean_val = img_float.mean()
    if mean_val > 0:
        scale = 128.0 / mean_val
        img_norm = np.clip(img_float * scale, 0, 255).astype(np.uint8)
    else:
        img_norm = img.copy()
    return img_norm


def resize_img(img: np.ndarray, size: int = 512) -> np.ndarray:
    return cv2.resize(img, (size, size))


# Pipeline definitions: (name, function_or_chain)
def build_pipelines(params: dict) -> Dict[str, callable]:
    """Xây dựng tất cả pipeline tiền xử lý với tham số có thể cấu hình."""

    def pipeline_original(img):
        return resize_img(crop_roi(img))

    def pipeline_roi(img):
        return resize_img(crop_roi(img))

    def pipeline_clahe(img):
        roi = resize_img(crop_roi(img))
        return apply_clahe(roi,
                           clip_limit=params['clahe_clip'],
                           tile_grid_size=params['clahe_tile'])

    def pipeline_ben(img):
        roi = resize_img(crop_roi(img))
        return apply_ben(roi, sigma_x=params['ben_sigma'])

    def pipeline_imgtype(img):
        roi = resize_img(crop_roi(img))
        return apply_imgtype(roi)

    def pipeline_ben_clahe(img):
        roi = resize_img(crop_roi(img))
        ben = apply_ben(roi, sigma_x=params['ben_sigma'])
        return apply_clahe(ben,
                           clip_limit=params['clahe_clip'],
                           tile_grid_size=params['clahe_tile'])

    return {
        "original":  pipeline_original,
        "roi":       pipeline_roi,
        "clahe":     pipeline_clahe,
        "ben":       pipeline_ben,
        "imgtype":   pipeline_imgtype,
        "ben+clahe": pipeline_ben_clahe,
    }


# ─────────────────────────────────────────────
# 2. PROXY METRICS
# ─────────────────────────────────────────────

def compute_entropy(img: np.ndarray) -> float:
    """Shannon entropy trên grayscale — đo lượng thông tin/chi tiết."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 256))
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return float(-np.sum(hist * np.log2(hist)))


def compute_michelson_contrast(img: np.ndarray) -> float:
    """Michelson contrast = (Imax - Imin) / (Imax + Imin)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    i_max = float(gray.max())
    i_min = float(gray.min())
    denom = i_max + i_min
    return (i_max - i_min) / denom if denom > 0 else 0.0


def compute_local_contrast(img: np.ndarray) -> float:
    """Std của Laplacian — đo độ sắc nét / edge sharpness."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.std())


def compute_ssim(img_proc: np.ndarray, img_ref: np.ndarray) -> float:
    """SSIM giữa ảnh đã xử lý và ảnh gốc (ROI + resize)."""
    if not HAS_SKIMAGE:
        return float('nan')
    g1 = cv2.cvtColor(img_proc, cv2.COLOR_BGR2GRAY) if len(img_proc.shape) == 3 else img_proc
    g2 = cv2.cvtColor(img_ref,  cv2.COLOR_BGR2GRAY) if len(img_ref.shape)  == 3 else img_ref
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]))
    score, _ = ssim(g1, g2, full=True)
    return float(score)


def compute_vessel_score(img: np.ndarray) -> float:
    """
    Proxy vessel score: std của ảnh sau unsharp mask trên kênh xanh lá
    (mạch máu nổi bật nhất ở kênh Green).
    Nếu có scikit-image: dùng Frangi filter (chính xác hơn).
    """
    green = img[:, :, 1] if len(img.shape) == 3 else img
    if HAS_SKIMAGE:
        # Frangi vessel enhancement (scale range phù hợp ảnh 512px)
        vessel = frangi(green.astype(np.float64) / 255.0,
                        sigmas=range(1, 4), black_ridges=False)
        return float(vessel.mean() * 1000)  # scale để dễ đọc
    else:
        # Fallback: unsharp mask response
        blur = cv2.GaussianBlur(green, (0, 0), sigmaX=2)
        sharpened = cv2.addWeighted(green, 2, blur, -1, 0)
        return float(sharpened.std())


@dataclass
class MetricResult:
    pipeline: str
    entropy: float = 0.0
    michelson_contrast: float = 0.0
    local_contrast: float = 0.0
    ssim_vs_original: float = 0.0
    vessel_score: float = 0.0

    def to_dict(self):
        return asdict(self)


def evaluate_image(img_original: np.ndarray,
                   pipelines: Dict[str, callable],
                   img_ref: np.ndarray) -> List[MetricResult]:
    """Đánh giá tất cả pipeline trên 1 ảnh."""
    results = []
    for name, fn in pipelines.items():
        try:
            processed = fn(img_original)
            r = MetricResult(pipeline=name)
            r.entropy            = compute_entropy(processed)
            r.michelson_contrast = compute_michelson_contrast(processed)
            r.local_contrast     = compute_local_contrast(processed)
            r.ssim_vs_original   = compute_ssim(processed, img_ref)
            r.vessel_score       = compute_vessel_score(processed)
            results.append(r)
        except Exception as e:
            print(f"  [ERROR] pipeline={name}: {e}")
    return results


# ─────────────────────────────────────────────
# 3. AGGREGATION & RANKING
# ─────────────────────────────────────────────

METRIC_WEIGHTS = {
    # (weight, higher_is_better)
    "entropy":            (0.25, True),
    "michelson_contrast": (0.20, True),
    "local_contrast":     (0.25, True),
    "ssim_vs_original":   (0.15, True),   # không quá cao → tránh under-processing
    "vessel_score":       (0.15, True),
}

# Giải thích ý nghĩa từng metric
METRIC_EXPLAIN = {
    "entropy":            "Lượng thông tin (chi tiết) trong ảnh. Cao hơn = tốt hơn (trừ khi do noise).",
    "michelson_contrast": "Tương phản toàn cục. Cao hơn = dải tông rộng hơn.",
    "local_contrast":     "Độ sắc nét cục bộ (edge strength). Cao hơn = ranh giới tổn thương rõ hơn.",
    "ssim_vs_original":   "Bảo toàn cấu trúc so ảnh gốc. Không nên quá thấp (mất thông tin) hay quá cao (không xử lý gì).",
    "vessel_score":       "Proxy mức độ nổi bật mạch máu. Cao hơn = vessel enhancement tốt hơn.",
}


def aggregate_results(all_results: List[List[MetricResult]]) -> Dict[str, Dict]:
    """Tổng hợp kết quả trung bình trên nhiều ảnh."""
    from collections import defaultdict
    accum = defaultdict(lambda: {k: [] for k in METRIC_WEIGHTS})

    for img_results in all_results:
        for r in img_results:
            for metric in METRIC_WEIGHTS:
                val = getattr(r, metric)
                if not np.isnan(val):
                    accum[r.pipeline][metric].append(val)

    summary = {}
    for pipeline, metrics in accum.items():
        summary[pipeline] = {
            metric: {
                "mean": float(np.mean(vals)) if vals else float('nan'),
                "std":  float(np.std(vals))  if vals else float('nan'),
            }
            for metric, vals in metrics.items()
        }
    return summary


def compute_composite_score(summary: Dict) -> Dict[str, float]:
    """
    Tính composite score có trọng số.
    Mỗi metric được normalize về [0,1] trên các pipeline,
    sau đó nhân trọng số và cộng lại.
    """
    pipelines = list(summary.keys())
    metrics_list = list(METRIC_WEIGHTS.keys())

    # Thu thập mean values
    matrix = {}
    for p in pipelines:
        matrix[p] = {m: summary[p][m]["mean"] for m in metrics_list}

    # Normalize từng metric
    normalized = {p: {} for p in pipelines}
    for m in metrics_list:
        vals = np.array([matrix[p][m] for p in pipelines])
        nan_mask = np.isnan(vals)
        if nan_mask.all():
            for p in pipelines:
                normalized[p][m] = 0.0
            continue
        valid_vals = vals[~nan_mask]
        v_min, v_max = valid_vals.min(), valid_vals.max()
        for i, p in enumerate(pipelines):
            if nan_mask[i]:
                normalized[p][m] = 0.0
            else:
                norm = (vals[i] - v_min) / (v_max - v_min + 1e-8)
                _, higher_is_better = METRIC_WEIGHTS[m]
                normalized[p][m] = norm if higher_is_better else (1.0 - norm)

    # Weighted sum
    scores = {}
    for p in pipelines:
        score = sum(
            METRIC_WEIGHTS[m][0] * normalized[p][m]
            for m in metrics_list
        )
        scores[p] = round(score, 4)

    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))


# ─────────────────────────────────────────────
# 4. REPORTING
# ─────────────────────────────────────────────

def print_report(summary: Dict, composite_scores: Dict):
    """In báo cáo đẹp ra terminal."""
    RESET = "\033[0m"; BOLD = "\033[1m"; GREEN = "\033[92m"
    CYAN  = "\033[96m"; YELLOW = "\033[93m"; DIM = "\033[2m"

    print(f"\n{BOLD}{'='*65}{RESET}")
    print(f"{BOLD}  APTOS PREPROCESSING QUALITY REPORT{RESET}")
    print(f"{'='*65}")

    # Metric descriptions
    print(f"\n{CYAN}{BOLD}METRIC GUIDE:{RESET}")
    for m, desc in METRIC_EXPLAIN.items():
        w, hib = METRIC_WEIGHTS[m]
        direction = "↑ cao hơn = tốt" if hib else "↓ thấp hơn = tốt"
        print(f"  {YELLOW}{m:<22}{RESET} (w={w}) {DIM}{direction}{RESET}")
        print(f"  {DIM}  → {desc}{RESET}")

    # Per-metric table
    print(f"\n{CYAN}{BOLD}MEAN VALUES PER PIPELINE:{RESET}")
    col_w = 14
    header = f"{'Pipeline':<14}" + "".join(f"{m[:13]:>{col_w}}" for m in METRIC_WEIGHTS)
    print(f"  {BOLD}{header}{RESET}")
    print(f"  {'-'*(14 + col_w*len(METRIC_WEIGHTS))}")

    # Find best per metric
    best_per_metric = {}
    for m in METRIC_WEIGHTS:
        vals = {p: summary[p][m]["mean"] for p in summary}
        _, hib = METRIC_WEIGHTS[m]
        best_per_metric[m] = max(vals, key=vals.get) if hib else min(vals, key=vals.get)

    for pipeline in summary:
        row = f"  {pipeline:<14}"
        for m in METRIC_WEIGHTS:
            val = summary[pipeline][m]["mean"]
            cell = f"{val:>13.4f}"
            if pipeline == best_per_metric[m]:
                row += f"{GREEN}{BOLD}{cell}{RESET}"
            else:
                row += cell
        print(row)

    # Composite ranking
    print(f"\n{CYAN}{BOLD}COMPOSITE SCORE RANKING:{RESET}")
    print(f"  {DIM}(Weighted normalized score — higher = better overall){RESET}\n")
    medals = ["🥇", "🥈", "🥉"]
    for i, (pipeline, score) in enumerate(composite_scores.items()):
        medal = medals[i] if i < 3 else f"  {i+1}."
        bar_len = int(score * 40)
        bar = "█" * bar_len + "░" * (40 - bar_len)
        color = GREEN if i == 0 else RESET
        print(f"  {medal} {color}{pipeline:<14}{RESET} {bar} {BOLD}{score:.4f}{RESET}")

    print(f"\n{BOLD}{'='*65}{RESET}")
    ranked = list(composite_scores.keys())
    print(f"\n{GREEN}{BOLD}✓ TOP-3 CONFIGS ĐỀ NGHỊ TRAIN MODEL:{RESET}")
    for i, p in enumerate(ranked[:3]):
        print(f"  {i+1}. {p}")
    print(f"\n{DIM}→ Train model với top-3 config này để xác nhận bằng QWK thực sự.{RESET}\n")


def save_csv(summary: Dict, composite_scores: Dict, path: str):
    """Lưu kết quả ra CSV."""
    if not HAS_PANDAS:
        print("[WARN] pandas không có, không thể lưu CSV.")
        return
    rows = []
    for pipeline, metrics in summary.items():
        row = {"pipeline": pipeline, "composite_score": composite_scores.get(pipeline, float('nan'))}
        for m, stats in metrics.items():
            row[f"{m}_mean"] = stats["mean"]
            row[f"{m}_std"]  = stats["std"]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("composite_score", ascending=False)
    df.to_csv(path, index=False)
    print(f"[INFO] Kết quả đã lưu: {path}")


def save_json(summary: Dict, composite_scores: Dict, path: str):
    """Lưu kết quả ra JSON."""
    output = {
        "composite_scores": composite_scores,
        "detailed_metrics": summary,
        "metric_weights": {k: {"weight": v[0], "higher_is_better": v[1]}
                           for k, v in METRIC_WEIGHTS.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"[INFO] JSON đã lưu: {path}")


# ─────────────────────────────────────────────
# 5. PARAMETER GRID SEARCH (optional)
# ─────────────────────────────────────────────

CLAHE_CLIP_GRID  = [1.0, 2.0, 3.0, 4.0]
CLAHE_TILE_GRID  = [4, 8, 16]
BEN_SIGMA_GRID   = [10, 15, 20, 30]


def grid_search_clahe(images: List[np.ndarray], n_samples: int = 30):
    """Grid search cho CLAHE parameters."""
    print("\n[GRID SEARCH] CLAHE parameters...")
    sample = images[:n_samples]
    best_score = -1
    best_params = {}
    results_grid = []

    for clip in CLAHE_CLIP_GRID:
        for tile in CLAHE_TILE_GRID:
            scores = []
            for img in sample:
                roi = resize_img(crop_roi(img))
                processed = apply_clahe(roi, clip_limit=clip, tile_grid_size=tile)
                # Composite của 3 metrics quan trọng nhất
                e = compute_entropy(processed)
                lc = compute_local_contrast(processed)
                vs = compute_vessel_score(processed) if HAS_SKIMAGE else lc
                # Trừ penalty nếu entropy quá cao (có thể là noise)
                score = 0.4*e + 0.35*lc + 0.25*vs
                scores.append(score)
            mean_score = np.mean(scores)
            results_grid.append({
                "clip": clip, "tile": tile, "score": round(mean_score, 4)
            })
            if mean_score > best_score:
                best_score = mean_score
                best_params = {"clahe_clip": clip, "clahe_tile": tile}

    # Print grid
    print(f"\n  {'clip\\tile':<12}", end="")
    for t in CLAHE_TILE_GRID:
        print(f"  tile={t:2d}", end="")
    print()
    for clip in CLAHE_CLIP_GRID:
        print(f"  clip={clip:<7}", end="")
        for tile in CLAHE_TILE_GRID:
            s = next(r["score"] for r in results_grid if r["clip"]==clip and r["tile"]==tile)
            marker = " ★" if (clip==best_params["clahe_clip"] and tile==best_params["clahe_tile"]) else "  "
            print(f"  {s:.3f}{marker}", end="")
        print()

    print(f"\n  → Best CLAHE params: clipLimit={best_params['clahe_clip']}, "
          f"tileGridSize=({best_params['clahe_tile']},{best_params['clahe_tile']})")
    return best_params


def grid_search_ben(images: List[np.ndarray], n_samples: int = 30):
    """Grid search cho Ben Graham sigmaX."""
    print("\n[GRID SEARCH] Ben Graham sigmaX...")
    sample = images[:n_samples]
    best_score = -1
    best_sigma = 10

    print(f"\n  {'sigmaX':<10} {'entropy':>10} {'local_contrast':>16} {'vessel':>10} {'composite':>12}")
    print(f"  {'-'*60}")

    for sigma in BEN_SIGMA_GRID:
        scores_e, scores_lc, scores_vs = [], [], []
        for img in sample:
            roi = resize_img(crop_roi(img))
            processed = apply_ben(roi, sigma_x=sigma)
            scores_e.append(compute_entropy(processed))
            scores_lc.append(compute_local_contrast(processed))
            scores_vs.append(compute_vessel_score(processed) if HAS_SKIMAGE else compute_local_contrast(processed))

        e_mean  = np.mean(scores_e)
        lc_mean = np.mean(scores_lc)
        vs_mean = np.mean(scores_vs)
        composite = 0.35*e_mean + 0.40*lc_mean + 0.25*vs_mean

        marker = " ★" if composite > best_score else ""
        print(f"  sigma={sigma:<5} {e_mean:>10.4f} {lc_mean:>16.4f} {vs_mean:>10.4f} {composite:>10.4f}{marker}")

        if composite > best_score:
            best_score = composite
            best_sigma = sigma

    print(f"\n  → Best Ben sigma: sigmaX={best_sigma}")
    return {"ben_sigma": best_sigma}


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def load_images(data_dir: str, n_samples: int,
                extensions: tuple = (".png", ".jpg", ".jpeg")) -> List[np.ndarray]:
    """Load ảnh từ thư mục."""
    paths = []
    for ext in extensions:
        paths.extend(Path(data_dir).rglob(f"*{ext}"))
    paths = sorted(paths)

    if len(paths) == 0:
        raise FileNotFoundError(f"Không tìm thấy ảnh trong: {data_dir}")

    if n_samples < len(paths):
        # Stratified-like sampling: lấy đều từ đầu/giữa/cuối
        indices = np.linspace(0, len(paths)-1, n_samples, dtype=int)
        paths = [paths[i] for i in indices]

    print(f"[INFO] Load {len(paths)} ảnh từ {data_dir}...")
    images = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            images.append(img)
        else:
            print(f"  [WARN] Không đọc được: {p}")

    print(f"[INFO] Loaded {len(images)} ảnh thành công.")
    return images


def main():
    parser = argparse.ArgumentParser(
        description="APTOS Preprocessing Quality Evaluator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Đánh giá cơ bản
  python preprocess_evaluator.py --data_dir ./train_images --n_samples 100

  # Kèm grid search tham số
  python preprocess_evaluator.py --data_dir ./train_images --n_samples 100 --grid_search

  # Lưu kết quả
  python preprocess_evaluator.py --data_dir ./train_images --n_samples 200 --save_csv results.csv --save_json results.json

  # Custom params
  python preprocess_evaluator.py --data_dir ./train_images --clahe_clip 3.0 --clahe_tile 8 --ben_sigma 15
        """
    )
    parser.add_argument("--data_dir",    type=str, required=True, help="Đường dẫn thư mục ảnh APTOS")
    parser.add_argument("--n_samples",   type=int, default=100,   help="Số ảnh sample (default: 100)")
    parser.add_argument("--grid_search", action="store_true",     help="Chạy grid search để tìm best params")
    parser.add_argument("--clahe_clip",  type=float, default=2.0, help="CLAHE clipLimit (default: 2.0)")
    parser.add_argument("--clahe_tile",  type=int,   default=8,   help="CLAHE tileGridSize (default: 8)")
    parser.add_argument("--ben_sigma",   type=float, default=10.0,help="Ben Graham sigmaX (default: 10.0)")
    parser.add_argument("--save_csv",    type=str,   default="",  help="Lưu kết quả ra CSV")
    parser.add_argument("--save_json",   type=str,   default="",  help="Lưu kết quả ra JSON")
    args = parser.parse_args()

    # Load images
    images = load_images(args.data_dir, args.n_samples)

    # Grid search trước nếu được yêu cầu
    params = {
        "clahe_clip": args.clahe_clip,
        "clahe_tile": args.clahe_tile,
        "ben_sigma":  args.ben_sigma,
    }

    if args.grid_search:
        gs_clahe = grid_search_clahe(images, n_samples=min(50, len(images)))
        gs_ben   = grid_search_ben(images,   n_samples=min(50, len(images)))
        params.update(gs_clahe)
        params.update(gs_ben)
        print(f"\n[INFO] Params sau grid search: {params}")

    # Build pipelines
    pipelines = build_pipelines(params)
    print(f"\n[INFO] Đánh giá {len(pipelines)} pipelines trên {len(images)} ảnh...")

    # Evaluate
    all_results = []
    for i, img in enumerate(images):
        if (i+1) % 20 == 0:
            print(f"  [{i+1}/{len(images)}] processing...")
        img_ref = resize_img(crop_roi(img))  # reference = roi only
        results = evaluate_image(img, pipelines, img_ref)
        all_results.append(results)

    # Aggregate
    summary = aggregate_results(all_results)
    composite_scores = compute_composite_score(summary)

    # Report
    print_report(summary, composite_scores)

    # Save
    if args.save_csv:
        save_csv(summary, composite_scores, args.save_csv)
    if args.save_json:
        save_json(summary, composite_scores, args.save_json)


if __name__ == "__main__":
    main()
