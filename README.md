# Dự báo giá bất động sản – Ames Housing

Bài tập lớn Khai phá Dữ liệu (CO3029) – HK261, Trường Đại học Bách khoa – ĐHQG TP.HCM.

## Thành viên

| Họ và tên | MSSV | Lớp |
|---|---|---|
| Nguyễn Văn Đức | 2310790 | L02 |
| Nguyễn Mai Huy Phát | 2312589 | L01 |
| Phạm Thanh Tín | 2313459 | L01 |

## Giới thiệu

Đề tài 06 – Urban Real Estate Valuation & Hedonic Pricing.

Dự báo giá bán bất động sản trên Ames Housing Dataset (2.930 mẫu, 79 thuộc tính đầu vào) bằng Ridge Regression, Random Forest, ElasticNet và LightGBM.

- [Ứng dụng Streamlit](https://co3029-ames-housing.streamlit.app/)

## Kết quả thực nghiệm

Kết quả được tạo lại bằng các script training và tổng hợp tại `results/research/model_comparison.csv`. Không sử dụng kết quả của pipeline cũ.

Các mô hình được lựa chọn cấu hình bằng 5-fold cross-validation trên 2.344 mẫu development và đánh giá trên 586 mẫu holdout.

Ứng dụng hỗ trợ dự báo bằng bốn mô hình nghiên cứu và chế độ nhập nhanh sử dụng Ridge với sáu thuộc tính, kết hợp Split Conformal Prediction.

## Cài đặt và chạy

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

## Huấn luyện và đánh giá

```bash
python scripts/export_shared_data.py
python scripts/eda.py
python scripts/export_fitted_previews.py
python src/training/train_ridge.py
python src/training/train_random_forest.py
python src/training/train_elasticnet.py
python src/training/train_lightgbm.py
python scripts/collect_results.py
python scripts/evaluate_demo_interval.py
```

## Kiểm thử

```bash
python -m pytest -q
```

## Cấu trúc dự án

```text
app/        Giao diện Streamlit
data/       Dataset và dữ liệu dẫn xuất
models/     Model artifacts
results/    Kết quả thực nghiệm
scripts/    Các script hỗ trợ
src/        Tiền xử lý, huấn luyện và dự báo
tests/      Unit tests
```

## Sử dụng AI

ChatGPT được sử dụng để hỗ trợ tham khảo phương pháp, giải thích thuật toán, rà soát mã nguồn và cải thiện cách trình bày. Chi tiết được trình bày trong báo cáo.
