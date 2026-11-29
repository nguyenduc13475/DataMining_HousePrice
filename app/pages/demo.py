import numpy as np
import pandas as pd
import streamlit as st

from app.shared import (
    currency,
    load_data,
    load_results,
    page_hero,
    scope_notice,
)
from src.demo_interval import NUM, bounds, explain, fit_demo
from src.research_demo import make_frozen_model, prepare_input


@st.cache_resource(show_spinner="Huấn luyện Ridge và hiệu chuẩn khoảng dự đoán…")
def trained_demo():
    X, y, _, _ = load_data()
    return fit_demo(X, y)


def render_quick():
    try:
        model, info, train = trained_demo()
    except Exception as exc:
        st.error(f"Không thể huấn luyện demo: {exc}")
        return
    st.caption(
        "Thí nghiệm ứng dụng riêng: 6 thuộc tính trước giao dịch; không phải bốn pipeline nghiên cứu."
    )
    levels = sorted(train.neighborhood.dropna().unique().tolist())
    with st.form("house-price-form"):
        c1, c2, c3 = st.columns(3)
        area = c1.number_input("Diện tích sinh hoạt (ft²)", 300, 6000, 1500, 50)
        quality = c2.slider("Chất lượng hoàn thiện", 1, 10, 6)
        bedrooms = c3.number_input("Phòng ngủ", 0, 8, 3, 1)
        c4, c5, c6 = st.columns(3)
        baths = c4.number_input("Phòng tắm đầy đủ", 0, 5, 2, 1)
        year = c5.number_input("Năm xây dựng", 1872, 2010, 2000, 1)
        neighborhood = c6.selectbox("Khu vực Ames (mã Neighborhood)", levels)
        submitted = st.form_submit_button("Tính giá dự đoán", type="primary")
    a, b, c = st.columns(3)
    a.metric("MAE holdout", currency(info["mae"]))
    b.metric("Coverage holdout", f"{info['coverage']:.1%}")
    c.metric("Độ rộng trung bình", currency(info["mean_width"]))
    if submitted:
        values = pd.DataFrame(
            [
                dict(
                    zip(NUM, [area, quality, bedrooms, baths, year]),
                    neighborhood=neighborhood,
                )
            ]
        )
        pred = float(model.predict(values)[0])
        lo, hi = bounds(pred, info["q"])
        st.metric("Giá dự đoán lịch sử", currency(pred))
        st.metric("Khoảng dự đoán (mục tiêu 95%)", f"{currency(lo)} – {currency(hi)}")
        warnings = []
        for name in NUM:
            low, high = train[name].quantile([0.01, 0.99])
            if not low <= values[name].iloc[0] <= high:
                warnings.append(name)
        if warnings:
            st.warning(
                "Ngoài vùng phân vị 1–99% của tập fit: "
                + ", ".join(warnings)
                + ". Coverage cho trường hợp ngoại suy không được bảo đảm."
            )
        with st.expander("Giải thích dự đoán"):
            frame = explain(model, values)
            st.dataframe(
                frame.sort_values("Contribution", key=abs, ascending=False),
                hide_index=True,
            )
            st.caption(
                "Đóng góp trên log-score, không phải tác động nhân quả. Cộng intercept và toàn bộ đóng góp rồi áp dụng exp."
            )
    st.write(
        f"Fit: {info['n_fit']} · Calibration: {info['n_cal']} · Holdout: {info['n_test']} · Alpha: {info['alpha']:.5g}"
    )
    st.caption(
        "Split conformal: coverage biên tối thiểu 95% dưới giả thiết exchangeability; không phải xác suất riêng cho từng căn nhà hay khoảng tin cậy của kỳ vọng. Không sử dụng để định giá hiện tại."
    )


@st.cache_resource(
    show_spinner="Fit pipeline nghiên cứu trên development…", max_entries=4
)
def trained_research(name, payload):
    X, y, dev, _ = load_data()
    model = make_frozen_model(name, payload)
    model.fit(X.iloc[dev], y.iloc[dev])
    return model


def render_research():
    X, y, _, test = load_data()
    results = load_results()
    if not results:
        st.error("Không tìm thấy cấu hình mô hình trong results/.")
        return
    names = list(results)
    name = st.selectbox(
        "Mô hình nghiên cứu",
        names,
        index=names.index(min(names, key=lambda n: results[n]["cv_mae"]["mean"])),
    )
    st.caption(
        f"Pipeline nhận {X.shape[1]} thuộc tính gốc và tự tạo đặc trưng dẫn xuất. Fit lại cấu hình đã chọn bằng CV trên development; không tuning lại hoặc fit trên holdout."
    )
    st.warning(
        "Các mô hình này nghiên cứu giá giao dịch lịch sử, có cả thông tin thời điểm và điều kiện bán. Không dùng để định giá trước giao dịch khi thiếu các thông tin đó. Khoảng dự đoán 95% của Ridge nhập nhanh không áp dụng cho các pipeline này."
    )
    source = st.radio("Nguồn dữ liệu", ["Chọn mẫu holdout", "Tải CSV"], horizontal=True)
    if source == "Chọn mẫu holdout":
        row = st.selectbox(
            "Chỉ số dòng trong dataset (holdout)", sorted(map(int, test))
        )
        frame = X.iloc[[row]].copy()
        with st.expander("Xem toàn bộ thuộc tính đầu vào", expanded=False):
            preview = frame.T.rename(columns={row: "Giá trị"})
            preview["Giá trị"] = preview["Giá trị"].astype("string").fillna("NaN")
            st.dataframe(preview, width="stretch")
        if st.button("Dự báo mẫu holdout", type="primary"):
            try:
                model = trained_research(name, results[name])
                pred = float(model.predict(frame)[0])
                truth = float(y.iloc[row])
                a, b, c = st.columns(3)
                a.metric("Giá dự báo", currency(pred))
                b.metric("Giá thực tế", currency(truth))
                c.metric("Sai số tuyệt đối", currency(abs(pred - truth)))
            except Exception as exc:
                st.error(f"Không thể dự báo: {exc}")
    else:
        st.write(
            "CSV phải có đủ các cột thuộc tính gốc. Giá trị thiếu được xử lý bởi pipeline; không tự điền toàn bộ cột bị thiếu. Tên cột Ames gốc hoặc snake_case đều được chấp nhận."
        )
        st.download_button(
            "Tải CSV mẫu (không có giá bán)",
            X.iloc[sorted(test)[:3]].to_csv(index=False).encode("utf-8"),
            "ames_input_example.csv",
            "text/csv",
        )
        uploaded = st.file_uploader("CSV đầu vào", type=["csv"])
        if uploaded is not None and st.button("Dự báo CSV", type="primary"):
            try:
                raw = pd.read_csv(uploaded, low_memory=False)
                if len(raw) > 10000:
                    raise ValueError("Tối đa 10.000 dòng mỗi lượt.")
                frame = prepare_input(raw, X)
                model = trained_research(name, results[name])
                out = pd.DataFrame(
                    {
                        "row": np.arange(1, len(frame) + 1),
                        "predicted_sale_price_usd": model.predict(frame),
                    }
                )
                st.dataframe(out, hide_index=True, width="stretch")
                st.download_button(
                    "Tải kết quả CSV",
                    out.to_csv(index=False).encode("utf-8"),
                    "predictions.csv",
                    "text/csv",
                    on_click="ignore",
                )
            except Exception as exc:
                st.error(f"Không thể dự báo: {exc}")
    st.caption(
        "Dự báo được tính trực tiếp bằng pipeline đã fit, không đọc giá dự báo từ bảng kết quả lưu sẵn."
    )


def render():
    page_hero(
        "04 · APPLICATION",
        "Ước lượng giá nhà",
        "Nhập nhanh hoặc dự báo trực tiếp bằng pipeline nghiên cứu.",
        "LIVE",
    )
    scope_notice()
    mode = st.radio(
        "Chế độ dự báo",
        [
            "Dự báo nhanh (Ridge · 6 thuộc tính)",
            "Mô hình nghiên cứu (đầy đủ thuộc tính)",
        ],
        horizontal=True,
    )
    if mode.startswith("Dự báo nhanh"):
        render_quick()
    else:
        render_research()


render()
