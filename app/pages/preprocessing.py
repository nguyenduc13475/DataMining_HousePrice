import altair as alt
import streamlit as st

from app.shared import ROOT, full_table, page_hero, read_csv, scope_notice


def render():
    page_hero(
        "02 · DATA PREPARATION",
        "Xây pipeline để tránh leakage",
        "Tạo đặc trưng theo từng record; học imputer, encoder và scaler chỉ trong training fold; áp dụng cách tiền xử lý phù hợp từng họ model.",
        "79 / 85 / 91",
    )
    scope_notice()

    st.subheader("Quy trình tiền xử lý")
    stages = [
        ("Raw X", "79 predictor gốc"),
        ("FeatureBuilder", "0 / 6 / 12 đặc trưng mới"),
        ("Fold preprocessing", "impute · encode · scale"),
        ("Estimator", "fit trên training fold"),
    ]
    columns = st.columns(4)
    for col, (title, description) in zip(columns, stages):
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(description)
    st.info(
        "FeatureBuilder chỉ tạo các phép biến đổi theo dòng. Thống kê học từ dữ liệu (median, mean, scale, vocab) nằm trong sklearn Pipeline nên được fit lại ở từng fold."
    )

    st.subheader("Dữ liệu CSV tại các mốc preprocessing")
    csv_sources = {
        "Loại dữ liệu theo cột": "data/eda/dev_feature_types.csv",
        "Tỷ lệ missing theo cột": "data/eda/dev_missing_fraction.csv",
        "Training features sau row-wise FeatureBuilder": "data/processed/train_features.csv",
    }
    selected_csv = st.selectbox(
        "Chọn artifact CSV", list(csv_sources), key="preprocess_csv"
    )
    relative_path = csv_sources[selected_csv]
    if selected_csv == "Training features sau row-wise FeatureBuilder":
        mode = st.selectbox("Feature mode", ["none", "nonlinear", "all"], index=2)
        relative_path = f"data/processed/train_features_{mode}.csv"
    if not (ROOT / relative_path).exists():
        st.info(
            "Chạy scripts/export_shared_data.py và scripts/eda.py để tạo dữ liệu mới."
        )
        return
    csv_data = read_csv(relative_path)
    st.caption(
        f"`{relative_path}` · {len(csv_data):,} dòng. Đây là bảng dữ liệu thật của project."
    )
    if selected_csv == "Tỷ lệ missing theo cột":
        csv_data = csv_data.rename(
            columns={
                csv_data.columns[0]: "Feature",
                csv_data.columns[1]: "Missing fraction",
            }
        )
        csv_data["Missing %"] = (100 * csv_data["Missing fraction"]).round(2)
        st.dataframe(
            csv_data[["Feature", "Missing %"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Missing %": st.column_config.NumberColumn(
                    "Missing (%)",
                    format="%.2f%%",
                ),
            },
        )
        st.caption(
            "Biểu đồ: 15 thuộc tính thiếu nhiều nhất; bảng phía trên chứa đầy đủ."
        )
        view = csv_data.nlargest(15, "Missing %")
        chart = (
            alt.Chart(view)
            .mark_bar(color="#c27b4c")
            .encode(
                y=alt.Y("Feature:N", sort=view["Feature"].tolist(), title=None),
                x=alt.X(
                    "Missing fraction:Q",
                    title="Tỷ lệ thiếu",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%"),
                ),
                tooltip=["Feature:N", alt.Tooltip("Missing fraction:Q", format=".2%")],
            )
            .properties(height=370)
        )
        st.altair_chart(chart, width="stretch")
    elif selected_csv == "Loại dữ liệu theo cột":
        csv_data = csv_data.rename(
            columns={csv_data.columns[0]: "Feature", csv_data.columns[1]: "Data type"}
        )
        full_table(csv_data)
    else:
        targets = read_csv("data/processed/train_targets.csv")
        preview = csv_data.copy()
        preview.insert(0, "sale_price_USD", targets["sale_price"].to_numpy())
        engineered = preview.columns[80:].tolist()
        full_table(
            preview,
            [
                "sale_price_USD",
                "overall_qual",
                "gr_liv_area",
                "neighborhood",
                *engineered,
            ],
        )
        st.caption(
            "Features CSV theo mode đã chọn nhưng vẫn giữ category và NaN; nó chưa phải ma trận đã impute/encode/scale."
        )

    st.subheader("Mỗi loại dữ liệu cần xử lý khác nhau")
    cols = st.columns(3)
    cards = [
        (
            "Ridge · ElasticNet",
            "Median + missing indicators",
            "OneHotEncoder",
            "StandardScaler",
        ),
        (
            "Random Forest",
            "Median + missing indicators",
            "OneHotEncoder",
            "Không scale",
        ),
        ("LightGBM", "Giữ numeric NaN", "Pandas category", "Không scale"),
    ]
    for col, (title, numeric, categorical, scale) in zip(cols, cards):
        with col, st.container(border=True):
            st.markdown(f"### {title}")
            st.write(f"**Numeric**  \n{numeric}")
            st.write(f"**Categorical**  \n{categorical}")
            st.write(f"**Scale**  \n{scale}")


render()
