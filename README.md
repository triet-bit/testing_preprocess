# Hướng dẫn sử dụng Preprocess Evaluator

## Cách chạy

**Đánh giá cơ bản (100 ảnh, params mặc định):**
```bash
python preprocess_evaluator.py --data_dir ./train_images --n_samples 100
```

**Kèm grid search (tự tìm best clipLimit, tileGridSize, sigmaX):**
```bash
python preprocess_evaluator.py --data_dir ./train_images --n_samples 100 --grid_search
```

**Lưu kết quả ra file để paste vào báo cáo:**
```bash
python preprocess_evaluator.py --data_dir ./train_images --n_samples 200 \
    --grid_search --save_csv results.csv --save_json results.json
```

## Output bạn sẽ nhận được

1. **Bảng mean values** — highlight ô tốt nhất từng metric bằng màu xanh
2. **Composite score ranking** — thanh bar chart trực quan, từ cao xuống thấp
3. **Khuyến nghị top-3 config** để train model thực sự
4. **Grid search heatmap** (nếu bật `--grid_search`) — bảng clipLimit × tileGridSize và bảng sigmaX

## Ý nghĩa từng proxy metric

| Metric | Đo gì | Trọng số |
| :--- | :--- | :--- |
| **Entropy** | Lượng thông tin/chi tiết | 0.25 |
| **Michelson Contrast** | Dải tông toàn cục | 0.20 |
| **Local Contrast** | Độ sắc nét cạnh (Laplacian std) | 0.25 |
| **SSIM vs original** | Bảo toàn cấu trúc | 0.15 |
| **Vessel Score** | Mức độ nổi bật mạch máu (Frangi) | 0.15 |
