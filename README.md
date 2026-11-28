# Dự báo giá bất động sản – Ames Housing

**Urban Real Estate Valuation & Hedonic Pricing**

Bài tập lớn học phần Khai phá Dữ liệu (Data Mining – CO3029), Học kỳ 261, Trường Đại học Bách khoa – Đại học Quốc gia TP.HCM.

## 1. Thành viên nhóm

| Họ và tên | MSSV | Lớp | Phân công |
|---|---|---|---|
| Nguyễn Văn Đức | 2310790 | L02 | Dữ liệu, EDA, Feature Engineering, tiền xử lý, giao thức thực nghiệm, tích hợp và tổng hợp báo cáo |
| Nguyễn Mai Huy Phát | 2312589 | L01 | Ridge Regression, Random Forest, đánh giá mô hình và phát triển ứng dụng demo |
| Phạm Thanh Tín | 2313459 | L01 | ElasticNet, LightGBM, đánh giá và phân tích kết quả thực nghiệm |

## 2. Giới thiệu đề tài

Đề tài số 06: Dự báo giá bất động sản đô thị (Urban Real Estate Valuation & Hedonic Pricing).

Bài tập lớn áp dụng các phương pháp hồi quy dữ liệu để ước lượng giá bán bất động sản dựa trên những thuộc tính mô tả căn nhà, bao gồm diện tích, chất lượng xây dựng, năm xây dựng, vị trí và các đặc điểm liên quan.

Quy trình thực hiện dựa trên các giai đoạn của KDD/CRISP-DM:

1. Hiểu bài toán và phân tích dữ liệu.
2. Làm sạch, biến đổi và xây dựng đặc trưng.
3. Huấn luyện và tối ưu siêu tham số.
4. Đánh giá, so sánh và diễn giải mô hình.
5. Tích hợp mô hình vào ứng dụng dự báo tương tác.

## 3. Ứng dụng trực tuyến

- [Streamlit Application](https://co3029-ames-housing.streamlit.app/)

Ứng dụng Streamlit cung cấp các chức năng:

- Khám phá và trực quan hóa dữ liệu.
- Minh họa quy trình tiền xử lý.
- Giải thích các thuật toán hồi quy.
- So sánh kết quả thực nghiệm.
- Minh họa quá trình huấn luyện, lưu và nạp mô hình.
- Dự báo giá nhà từ thông tin người dùng nhập.
- Cung cấp khoảng dự đoán với mức bao phủ mục tiêu 95%.

## 4. Tập dữ liệu

Bài tập lớn sử dụng Ames Housing Dataset, gồm các giao dịch bất động sản tại Ames, Iowa, Hoa Kỳ.

| Thông tin | Giá trị |
|---|---|
| Số mẫu | 2.930 |
| Số thuộc tính đầu vào ban đầu | 79 |
| Số đặc trưng sau Feature Engineering | 86 |
| Biến mục tiêu | SalePrice |
| Đơn vị giá | USD |
| Tập phát triển (Development) | 2.344 mẫu (80%) |
| Tập kiểm thử (Holdout) | 586 mẫu (20%) |

Dữ liệu được lưu tại `data/ames.csv`.

Các mã định danh không được sử dụng làm đặc trưng dự báo. Quá trình Feature Engineering bổ sung 7 đặc trưng dẫn xuất từ các thuộc tính ban đầu.

### Phân tích khám phá dữ liệu (EDA)

EDA được thực hiện trên tập phát triển, bao gồm:

- Thống kê mô tả các thuộc tính.
- Phân tích phân phối giá bán.
- Phân tích tỷ lệ dữ liệu khuyết thiếu.
- Phân tích tương quan giữa các thuộc tính và giá bán.
- Phân tích giá theo khu vực và chất lượng xây dựng.
- Nhận diện và rà soát các giao dịch ngoại biên.

Các kết quả phân tích được lưu trong `data/eda/` và `report/figures/`.

## 5. Tiền xử lý dữ liệu

Bài tập lớn xây dựng ba pipeline tiền xử lý phù hợp với đặc điểm của từng họ thuật toán.

| Thành phần | Ridge / ElasticNet | Random Forest | LightGBM |
|---|---|---|---|
| Feature Engineering | Có | Có | Có |
| Xử lý thiếu dữ liệu số | Median Imputation | Median Imputation | Native Missing Handling |
| Missing Indicator | Có | Có | Không bổ sung riêng |
| Mã hóa thuộc tính phân loại | One-hot Encoding | Ordinal Encoding | Native Categorical Features |
| Chuẩn hóa | StandardScaler | Không | Không |

Các pipeline được triển khai trong `src/preprocessing.py`.

Những phép biến đổi có tham số phụ thuộc vào dữ liệu được fit riêng trên tập huấn luyện của mỗi fold, nhằm hạn chế data leakage trong cross-validation.

Các ma trận dữ liệu đã tiền xử lý trong `data/fitted_previews/` phục vụ việc kiểm tra và minh họa, không được sử dụng trực tiếp để thực hiện cross-validation.

Các giao dịch ngoại biên được nhận diện và phân tích thay vì tự động loại bỏ mọi mẫu có giá trị bất thường.

## 6. Các mô hình hồi quy

Bài tập lớn triển khai và so sánh bốn thuật toán:

### Ridge Regression

Mô hình hồi quy tuyến tính sử dụng L2 Regularization nhằm kiểm soát độ lớn của các hệ số và hạn chế overfitting.

### Random Forest Regressor

Phương pháp ensemble kết hợp nhiều cây quyết định hồi quy để mô hình hóa các quan hệ phi tuyến và tương tác giữa các đặc trưng.

### ElasticNet

Mô hình hồi quy tuyến tính kết hợp L1 và L2 Regularization, cân bằng giữa khả năng lựa chọn đặc trưng và kiểm soát độ lớn của hệ số.

### LightGBM

Mô hình Gradient Boosting dựa trên cây quyết định, sử dụng các kỹ thuật tối ưu quá trình xây dựng cây và hỗ trợ trực tiếp thuộc tính phân loại cũng như dữ liệu khuyết thiếu.

Các mô hình được khảo sát thông qua hyperparameter tuning và các thí nghiệm phù hợp về biến đổi biến mục tiêu, bao gồm giá bán gốc và `log1p(SalePrice)`.

## 7. Giao thức thực nghiệm

Để đảm bảo tính nhất quán khi so sánh các mô hình, nhóm sử dụng giao thức chung:

- Train/test split: 80/20.
- Random seed của train/test split: 42.
- Cross-validation: 5-fold KFold.
- Shuffle: True.
- Random seed của cross-validation: 123.
- Tiêu chí chính để lựa chọn cấu hình: Cross-validation MAE.
- Các metric hồi quy được tính trên thang giá USD gốc.

Việc lựa chọn siêu tham số được thực hiện trên tập phát triển. Sau khi xác định cấu hình, mô hình được huấn luyện lại và đánh giá trên tập holdout.

## 8. Kết quả thực nghiệm

| Mô hình | CV MAE (USD) ↓ | Test MAE (USD) ↓ | Test RMSE (USD) ↓ | Test R² ↑ | Test MAPE (%) ↓ |
|---|---:|---:|---:|---:|---:|
| Ridge | 15,165.07 | 14,253.31 | 31,101.18 | 0.8794 | 7.8421 |
| Random Forest | 15,481.72 | 14,813.43 | 25,139.13 | 0.9212 | 8.0745 |
| ElasticNet | 14,660.05 | 14,267.02 | 31,953.77 | 0.8726 | 7.7807 |
| **LightGBM** | **13,600.11** | **13,059.58** | **21,149.34** | **0.9442** | **6.8963** |

LightGBM đạt kết quả tốt nhất trong bốn mô hình theo CV MAE và cả bốn metric trên tập holdout.

Kết quả chi tiết, cấu hình siêu tham số và các bảng cross-validation được lưu tại `results/`.

### Diễn giải mô hình

Bài tập lớn sử dụng các phương pháp diễn giải phù hợp với từng thuật toán:

- Phân tích hệ số hồi quy đối với Ridge và ElasticNet.
- Feature Importance đối với Random Forest và LightGBM.
- Phân tích sai số dự báo và residual plots.
- Phân tích độ nhạy với các mẫu ngoại biên và hiện tượng ngoại suy.

Những kết quả này mô tả hành vi của mô hình dự báo, không khẳng định quan hệ nhân quả giữa các thuộc tính và giá bán.

## 9. Ứng dụng dự báo giá nhà

Bên cạnh bốn mô hình nghiên cứu, bài tập lớn xây dựng hai mô hình Ridge với tập đặc trưng rút gọn để phục vụ nhập liệu và dự báo tương tác.

### Streamlit

Chế độ dự báo nhanh sử dụng sáu thuộc tính:

- Gr Liv Area – Diện tích sinh hoạt.
- Overall Qual – Chất lượng tổng thể.
- Bedroom AbvGr – Số phòng ngủ trên mặt đất.
- Full Bath – Số phòng tắm đầy đủ.
- Year Built – Năm xây dựng.
- Neighborhood – Khu vực.

Khoảng dự đoán được xây dựng bằng Split Conformal Prediction với mức bao phủ mục tiêu 95%.

Tập phát triển được chia thành 1.875 mẫu huấn luyện và 469 mẫu hiệu chuẩn. Tập holdout gồm 586 mẫu được sử dụng để đánh giá.

| Metric | Kết quả |
|---|---:|
| MAE | 21,914.38 USD |
| RMSE | 37,253.73 USD |
| R² | 0.8269 |
| MAPE | 11.6829% |
| Empirical Coverage | 92.66% |
| Mean Prediction Interval Width | 108,920.81 USD |

Mức 95% là mức bao phủ danh nghĩa của phương pháp, không phải tỷ lệ bao phủ quan sát được trên tập kiểm thử và không phải bảo đảm riêng cho từng bất động sản.

### Streamlit – Mô hình nghiên cứu

Chế độ này cho phép chọn Ridge, Random Forest, ElasticNet hoặc LightGBM (mặc định), chọn một mẫu holdout hoặc tải CSV có đủ 79 thuộc tính gốc. Pipeline tự sinh 7 đặc trưng dẫn xuất. Mô hình được fit lại theo cấu hình CV đã lưu trên development khi yêu cầu dự báo và cache trên server; không chạy lại tuning. Với mẫu holdout, ứng dụng hiển thị giá thực tế, giá dự báo và sai số tuyệt đối. Với CSV, ứng dụng xuất kết quả dự báo. Các pipeline này nghiên cứu giá giao dịch lịch sử và không sử dụng khoảng dự đoán của Ridge nhập nhanh.

## 10. Cấu trúc repository

```text
.
├── app/
│   ├── streamlit_app.py
│   ├── shared.py
│   └── pages/
├── data/
│   ├── ames.csv
│   ├── eda/
│   ├── processed/
│   └── fitted_previews/
├── docs/
│   └── tutorials/
├── members/
│   ├── member_a/
│   │   ├── train_ridge.py
│   │   ├── train_random_forest.py
│   │   └── train_static_ridge.py
│   └── member_b/
│       ├── train_elasticnet.py
│       └── train_lightgbm.py
├── models/
├── report/
│   ├── main.tex
│   ├── main.pdf
│   ├── member_a.tex
│   ├── member_b.tex
│   └── figures/
├── results/
│   ├── member_a/
│   ├── member_b/
│   └── audit/
├── scripts/
├── src/
├── tests/
├── requirements.txt
└── README.md
```

## 11. Cài đặt và sử dụng

### Yêu cầu môi trường

- Python 3.11 trở lên.
- Các thư viện được khai báo trong `requirements.txt`.
- XeLaTeX nếu cần biên dịch lại báo cáo.

Thực hiện các lệnh dưới đây từ thư mục gốc của repository.

### Cài đặt thư viện

```bash
python -m pip install -r requirements.txt
```

### Khởi chạy ứng dụng Streamlit

```bash
python -m streamlit run app/streamlit_app.py
```

Ứng dụng mặc định có thể được truy cập tại `http://localhost:8501`.

Không cần huấn luyện lại cả bốn mô hình nghiên cứu để sử dụng ứng dụng.

### Tái tạo dữ liệu và EDA

```bash
python scripts/export_shared_data.py
python scripts/export_fitted_previews.py
python scripts/eda.py
```

### Huấn luyện các mô hình nghiên cứu

```bash
python members/member_a/train_ridge.py
python members/member_a/train_random_forest.py
python members/member_b/train_elasticnet.py
python members/member_b/train_lightgbm.py
```

### Tổng hợp kết quả

```bash
python scripts/collect_results.py
```

### Tái tạo mô hình website tĩnh

```bash
python members/member_a/train_static_ridge.py
python scripts/export_web_results.py
```

### Đánh giá mô hình Streamlit

```bash
python scripts/evaluate_demo_interval.py
```

### Kiểm tra độ nhạy của mô hình

```bash
python scripts/audit_models.py
```

### Kiểm thử

```bash
python -m pytest -q
```

### Biên dịch báo cáo

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

## 12. Công nghệ sử dụng

| Công nghệ | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| NumPy | Tính toán số |
| Pandas | Xử lý và phân tích dữ liệu |
| SciPy | Tính toán khoa học |
| Scikit-learn | Tiền xử lý, huấn luyện và đánh giá mô hình |
| LightGBM | Gradient Boosting |
| Matplotlib | Trực quan hóa dữ liệu và kết quả |
| Streamlit | Ứng dụng tương tác |
| Joblib | Lưu và nạp mô hình |
| HTML, CSS, JavaScript | Website demo tĩnh |
| GitHub Actions / Pages | Triển khai website |
| Pytest | Kiểm thử |
| LaTeX | Báo cáo học thuật |

## 13. Hạn chế

- Tập dữ liệu phản ánh các giao dịch lịch sử tại Ames, Iowa, không đại diện trực tiếp cho thị trường bất động sản Việt Nam hoặc thị trường hiện tại.
- Các mô hình nghiên cứu sử dụng một số thuộc tính liên quan đến thời điểm và điều kiện giao dịch. Do đó, kết quả chưa đủ để khẳng định khả năng định giá trước giao dịch trong mọi trường hợp.
- Ordinal Encoding trong pipeline Random Forest có thể áp đặt thứ tự không phản ánh đúng bản chất của một số thuộc tính phân loại.
- Các mô hình demo sử dụng tập đặc trưng rút gọn nhằm đơn giản hóa quá trình nhập liệu, dẫn đến giới hạn về độ chính xác.
- Khoảng dự đoán Split Conformal phụ thuộc vào giả thiết exchangeability và không bảo đảm mức bao phủ riêng cho từng căn nhà.
- Kết quả từ một giao thức chia dữ liệu cố định không bảo đảm khả năng tổng quát hóa sang các khu vực hoặc giai đoạn thời gian khác.

## 14. Tài liệu

- [Báo cáo bài tập lớn](report/main.pdf)
- [Hợp đồng dữ liệu và giao thức mô hình](docs/TEAM_MODEL_CONTRACT.md)
- [Hướng dẫn sử dụng Streamlit](docs/STREAMLIT_GUIDE.md)
- [Tài liệu triển khai GitHub Pages](docs/README.md)
- [Tài liệu minh họa quy trình khai phá dữ liệu](docs/tutorials/README.md)
- [Ridge Regression và Random Forest](members/member_a/README.md)
- [ElasticNet và LightGBM](members/member_b/README.md)

## 15. Tài liệu tham khảo

1. De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. Journal of Statistics Education, 19(3).
2. Han, J., Pei, J., & Tong, H. (2022). Data Mining: Concepts and Techniques. Fourth Edition. Morgan Kaufmann.
3. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
4. [LightGBM Documentation](https://lightgbm.readthedocs.io/)
5. [Streamlit Documentation](https://docs.streamlit.io/)

## 16. Sử dụng công cụ AI và liêm chính học thuật

ChatGPT được sử dụng để hỗ trợ tham khảo phương pháp, rà soát mã nguồn, giải thích thuật toán, kiểm tra tính nhất quán của quy trình thực nghiệm và cải thiện cách trình bày tài liệu.

Các thành viên chịu trách nhiệm kiểm tra mã nguồn, xác nhận kết quả thực nghiệm và giải thích các quyết định kỹ thuật thuộc phần công việc của mình.

Phạm vi sử dụng AI được khai báo cụ thể trong báo cáo bài tập lớn theo quy định của học phần CO3029.

---

Data Mining – CO3029 | HK261

Faculty of Computer Science and Engineering

Ho Chi Minh City University of Technology (HCMUT)