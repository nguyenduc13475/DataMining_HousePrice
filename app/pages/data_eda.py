import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.shared import full_table, load_data, page_hero, read_csv, scope_notice


def render():
    X, y, dev_idx, _ = load_data()
    X_dev, y_dev = X.iloc[dev_idx], y.iloc[dev_idx]
    page_hero(
        "01 · DATA UNDERSTANDING",
        "Nhìn dữ liệu trước khi chọn mô hình",
        "Mọi quyết định làm sạch và biến đổi đều bắt đầu từ việc hiểu phân phối, độ thiếu, đơn vị và bối cảnh của từng thuộc tính.",
        "2,344",
    )
    scope_notice()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Development rows", f"{len(y_dev):,}")
    c2.metric("Predictors gốc", f"{X_dev.shape[1]}")
    c3.metric("Median SalePrice", f"${y_dev.median():,.0f}")
    c4.metric("Giá thiếu", f"{int(y_dev.isna().sum())}")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("Phân phối giá")
        counts, edges = np.histogram(y_dev, bins=24)
        histogram = pd.DataFrame(
            {
                "lower": edges[:-1],
                "upper": edges[1:],
                "count": counts,
            }
        )
        chart = (
            alt.Chart(histogram)
            .mark_bar(color="#365a49")
            .encode(
                x=alt.X(
                    "lower:Q",
                    title="Giá bán (USD)",
                    scale=alt.Scale(zero=False),
                    axis=alt.Axis(format="~s"),
                ),
                x2="upper:Q",
                y=alt.Y("count:Q", title="Số giao dịch"),
                tooltip=[
                    alt.Tooltip("lower:Q", title="Từ (USD)", format=",.0f"),
                    alt.Tooltip("upper:Q", title="Đến (USD)", format=",.0f"),
                    alt.Tooltip("count:Q", title="Số giao dịch"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")
        st.markdown(
            "Đuôi phải kéo dài; `log(y)` được thử như giả thuyết và so sánh với target gốc bằng CV."
        )
    with right, st.container(border=True):
        st.subheader("Dữ liệu thiếu · Top 12")
        missing_view = read_csv("data/eda/dev_missing_fraction.csv")
        missing_view = missing_view.rename(
            columns={
                missing_view.columns[0]: "Feature",
                missing_view.columns[1]: "Fraction",
            }
        )
        missing_view["Missing (%)"] = missing_view["Fraction"].mul(100)
        missing_view = missing_view.nlargest(12, "Missing (%)")
        chart = (
            alt.Chart(missing_view)
            .mark_bar(color="#c27b4c")
            .encode(
                y=alt.Y("Feature:N", sort=missing_view["Feature"].tolist(), title=None),
                x=alt.X(
                    "Fraction:Q",
                    title="Tỷ lệ thiếu",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%"),
                ),
                tooltip=[
                    "Feature:N",
                    alt.Tooltip("Fraction:Q", title="Tỷ lệ thiếu", format=".2%"),
                ],
            )
            .properties(height=320)
        )
        st.altair_chart(chart, width="stretch")
        st.markdown(
            "Thiếu có thể mang ý nghĩa (ví dụ không có tiện ích). Cách xử lý phụ thuộc model."
        )

    st.subheader("Quan hệ cần đặt giả thuyết")
    left, right = st.columns([1.1, 1])
    with left, st.container(border=True):
        scatter = pd.DataFrame(
            {
                "Diện tích sinh hoạt (ft²)": X_dev["gr_liv_area"],
                "SalePrice (USD)": y_dev,
            }
        ).dropna()
        st.markdown("**Giá bán theo diện tích sinh hoạt**")
        chart = (
            alt.Chart(scatter)
            .mark_circle(
                color="#365a49",
                size=24,
                opacity=0.35,
            )
            .encode(
                x=alt.X("Diện tích sinh hoạt (ft²):Q", scale=alt.Scale(zero=True)),
                y=alt.Y("SalePrice (USD):Q", scale=alt.Scale(zero=True)),
                tooltip=[
                    alt.Tooltip("Diện tích sinh hoạt (ft²):Q", format=",.0f"),
                    alt.Tooltip("SalePrice (USD):Q", format=",.0f"),
                ],
            )
            .properties(height=330)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            f"{len(scatter):,} giao dịch development có đủ hai thuộc tính. Quan hệ quan sát không chứng minh nhân quả."
        )
    with right, st.container(border=True):
        quality = read_csv("data/eda/dev_price_by_quality.csv")
        quality = quality.rename(columns={quality.columns[0]: "quality"})
        quality["quality"] = quality["quality"].astype(int)
        st.markdown("**Giá trung vị theo chất lượng tổng thể**")
        chart = (
            alt.Chart(quality)
            .mark_bar(color="#365a49")
            .encode(
                x=alt.X(
                    "quality:O",
                    sort=list(range(1, 11)),
                    title="Chất lượng tổng thể (1–10)",
                    axis=alt.Axis(labelAngle=0),
                ),
                y=alt.Y("median:Q", title="Giá trung vị (USD)"),
                tooltip=[
                    alt.Tooltip("quality:O", title="Chất lượng"),
                    alt.Tooltip("median:Q", title="Giá trung vị (USD)", format=",.0f"),
                    alt.Tooltip("count:Q", title="Số giao dịch"),
                ],
            )
            .properties(height=330)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Các bậc chất lượng cao thường đi kèm giá trung vị cao hơn trong mẫu Ames."
        )

    neighborhood = read_csv("data/eda/dev_price_by_neighborhood.csv")
    neighborhood = neighborhood.sort_values("median", ascending=False)
    st.subheader("Khác biệt giữa các khu vực")
    neighborhood["Khu vực (n)"] = neighborhood.apply(
        lambda r: f"{r['neighborhood']} (n={int(r['count'])})",
        axis=1,
    )
    chart = (
        alt.Chart(neighborhood)
        .mark_bar(color="#c27b4c")
        .encode(
            y=alt.Y(
                "Khu vực (n):N", sort=neighborhood["Khu vực (n)"].tolist(), title=None
            ),
            x=alt.X("median:Q", title="Giá trung vị (USD)"),
            tooltip=[
                alt.Tooltip("neighborhood:N", title="Khu vực"),
                alt.Tooltip("count:Q", title="Số giao dịch"),
                alt.Tooltip("median:Q", title="Giá trung vị (USD)", format=",.0f"),
            ],
        )
        .properties(height=max(360, 23 * len(neighborhood)))
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Toàn bộ khu vực trong development, sắp theo giá trung vị. n là số giao dịch; nhóm ít mẫu có trung vị kém ổn định hơn."
    )

    correlation = read_csv("data/eda/dev_numeric_price_correlation.csv")
    correlation = correlation.rename(columns={correlation.columns[0]: "feature"})
    correlation = correlation.dropna(subset=["correlation"]).copy()
    correlation["abs_correlation"] = correlation["correlation"].abs()
    correlation = correlation.nlargest(12, "abs_correlation")
    with st.expander("Tương quan tuyến tính với SalePrice · Top 12"):
        chart = (
            alt.Chart(correlation)
            .mark_bar()
            .encode(
                y=alt.Y("feature:N", sort=correlation["feature"].tolist(), title=None),
                x=alt.X(
                    "correlation:Q",
                    title="Hệ số Pearson",
                    scale=alt.Scale(zero=True, nice=True),
                ),
                color=alt.condition(
                    alt.datum.correlation >= 0,
                    alt.value("#365a49"),
                    alt.value("#c27b4c"),
                ),
                tooltip=["feature:N", alt.Tooltip("correlation:Q", format=".3f")],
            )
            .properties(height=350)
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Pearson correlation chỉ tóm tắt quan hệ tuyến tính từng cặp, không cho biết feature importance hay tác động nhân quả."
        )

    st.subheader("Bảng CSV của giai đoạn khám phá")
    csv_tables = {
        "Tóm tắt SalePrice": "data/eda/dev_price_summary.csv",
        "Giá theo khu vực": "data/eda/dev_price_by_neighborhood.csv",
        "Giá theo quality": "data/eda/dev_price_by_quality.csv",
        "Tương quan số": "data/eda/dev_numeric_price_correlation.csv",
        "Danh sách outlier để review": "data/eda/dev_outlier_review.csv",
    }
    csv_label = st.selectbox("Chọn bảng EDA", list(csv_tables), key="eda_csv")
    csv_path = csv_tables[csv_label]
    csv_frame = read_csv(csv_path)
    if "Unnamed: 0" in csv_frame.columns:
        csv_frame = csv_frame.rename(
            columns={
                "Unnamed: 0": "statistic"
                if csv_label == "Tóm tắt SalePrice"
                else "feature"
            }
        )
    st.caption(f"Nguồn: `{csv_path}` · {len(csv_frame):,} dòng")
    full_table(
        csv_frame,
        [
            "statistic",
            "feature",
            "quality",
            "neighborhood",
            "flag_review_only",
            "correlation",
            "median",
        ],
    )

    q1, q3 = y_dev.quantile([0.25, 0.75])
    iqr = q3 - q1
    flags = y_dev.lt(q1 - 1.5 * iqr) | y_dev.gt(q3 + 1.5 * iqr)
    st.subheader("Ngoại biên: đánh dấu để xem xét, không xóa tự động")
    st.write(
        f"Quy tắc IQR trên giá bán gốc gắn cờ {int(flags.sum())} / {len(y_dev):,} giá bán. Một giá cao có thể là giao dịch hợp lệ; cần đối chiếu thuộc tính và nguồn trước khi loại. Bảng dev_outlier_review.csv ở trên dùng IQR trên log(giá/diện tích), nên số lượng cờ có thể khác."
    )
    samples = X_dev.copy()
    samples.insert(0, "SalePrice USD", y_dev)
    samples.insert(1, "price_iqr_flag", flags)
    full_table(
        samples,
        [
            "SalePrice USD",
            "price_iqr_flag",
            "overall_qual",
            "gr_liv_area",
            "neighborhood",
            "lot_area",
        ],
    )


render()
