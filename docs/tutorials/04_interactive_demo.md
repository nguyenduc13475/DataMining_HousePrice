# 04 · Demo định giá và độ bất định

Chế độ nhập nhanh của Streamlit sử dụng Ridge riêng với năm biến số và Neighborhood (one-hot). Các thuộc tính này có thể biết trước giao dịch. GitHub Pages vẫn chạy Ridge 5 biến cũ. Hai demo không dùng metric của các pipeline 86 feature.

Development được chia tiếp 80/20 (seed 2026). Chỉ phần fit được dùng cho 5-fold GridSearchCV theo MAE, imputation, scaling, one-hot và fit Ridge trên log1p giá. Phần calibration chỉ dùng để tính sai số tuyệt đối trên USD. Với n sai số, lấy phần tử thứ ceil((n+1)*0.95) theo thứ tự tăng dần làm q. Khoảng dự đoán là [max(0, prediction-q), prediction+q]. Holdout giữ nguyên 586 mẫu, dùng đo MAE, RMSE, R², MAPE, coverage và độ rộng trung bình, không dùng chọn alpha hoặc q.

Đây là split conformal với bảo đảm coverage biên dưới giả thiết exchangeability, không bảo đảm 95% cho từng khu vực hay từng căn nhà. Khoảng có độ rộng gần cố định, có thể chưa phù hợp với nhà đắt tiền; không sử dụng cho giá hiện tại. Neighborhood là proxy vị trí có sẵn, không giả lập tọa độ hoặc khoảng cách tới trung tâm.

Chạy `python scripts/evaluate_demo_interval.py` để kiểm tra kết quả thực tế; chạy `python -m streamlit run app/streamlit_app.py` để mở ứng dụng. Model được cache trong phiên server, không train lại mỗi lần nhập liệu.

Kết quả chạy thực tế: R² = 0.8269, MAE = 21,914 USD, RMSE = 37,254 USD, MAPE = 11.68%, coverage = 92.66%, độ rộng trung bình = 108,921 USD. Không hiệu chỉnh q theo holdout.

## Chế độ mô hình nghiên cứu

Chọn Ridge, Random Forest, ElasticNet hoặc LightGBM; dự báo trực tiếp một mẫu holdout hoặc CSV đủ các thuộc tính gốc. Cấu hình CV đã lưu được fit lại trên development và cache. Pipeline tự tạo đặc trưng dẫn xuất. Không sử dụng khoảng dự đoán của chế độ nhập nhanh cho các mô hình này.
