"""Interactive, reproducible modeling lifecycle for the Ames regression study."""

from __future__ import annotations

import hashlib
import json
import re
import time

import joblib
import pandas as pd
import streamlit as st

from app.shared import (
    ROOT,
    currency,
    full_table,
    load_data,
    load_results,
    load_tuning_frame,
    metric_table,
    page_hero,
    render_explainability,
    scope_notice,
    tuning_table,
)
from src.research_demo import make_frozen_model

ARTIFACT_DIR = ROOT / "models"


def artifact_path(name: str, payload: dict):
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    return ARTIFACT_DIR / f"learnt_{slug}_{digest}.pkl"


def render():
    X, y, dev_idx, test_idx = load_data()
    results = load_results()
    page_hero(
        "05 · HANDS-ON MODELING",
        "Từ mẫu dữ liệu đến mô hình đã lưu",
        "Theo vòng đời huấn luyện: chọn mẫu quan sát, đọc CV và tuning, fit pipeline trên development, lưu rồi nạp model để dự đoán.",
        "FIT → LOAD",
    )
    scope_notice()
    if not results:
        st.error("Chưa có metrics. Hãy hoàn tất các script training của nhóm trước.")
        return

    model_name = st.selectbox("Chọn thuật toán", list(results), key="workflow_model")
    payload = results[model_name]
    path = artifact_path(model_name, payload)
    st.markdown(
        "Đi lần lượt năm bước. Kết quả CV/tuning đã được lưu trong CSV; nút ở bước 3 fit lại cấu hình đã chọn "
        "trên development."
    )
    steps = st.tabs(
        [
            "1 · Chọn mẫu",
            "2 · CV / Grid search",
            "3 · Fit & lưu .pkl",
            "4 · Nạp & dự đoán",
            "5 · Đánh giá / giải thích",
        ]
    )

    with steps[0]:
        st.subheader("Lấy mẫu để quan sát, không tạo lớp giả")
        st.write(
            "SalePrice là số liên tục nên đây là bài toán hồi quy, không có lớp mất cân bằng kiểu phân loại. "
            "Để minh họa các mức giá, development được chia thành ba phân vị thấp, giữa và cao. "
            "Các nhóm này chỉ giúp chọn record để xem; model vẫn học từ toàn bộ development set."
        )
        X_dev, y_dev = X.iloc[dev_idx], y.iloc[dev_idx]
        groups = pd.qcut(
            y_dev, q=3, labels=["Giá thấp · 1/3", "Giá giữa · 1/3", "Giá cao · 1/3"]
        )
        counts = (
            groups.value_counts().reindex(groups.cat.categories).rename("Số giao dịch")
        )
        st.bar_chart(counts, color="#365a49", height=220)
        group_name = st.selectbox(
            "Chọn nhóm để xem record",
            ["Tất cả", *groups.cat.categories],
            key="price_group",
        )
        mask = groups.notna() if group_name == "Tất cả" else groups.eq(group_name)
        sample = X_dev.loc[mask].copy()
        sample.insert(0, "SalePrice (USD)", y_dev.loc[mask])
        full_table(
            sample.sort_values("SalePrice (USD)"),
            ["SalePrice (USD)", "overall_qual", "gr_liv_area", "neighborhood"],
        )
        st.caption(
            "Record được lấy từ development để xem cấu trúc. Holdout vẫn được giữ riêng để đánh giá cuối."
        )

    with steps[1]:
        st.subheader("Đọc bằng chứng từ cross-validation")
        tuning_method = payload.get("tuning", {}).get("method", "Cross-validation")
        st.write(
            f"**Phương pháp:** {tuning_method}. **Giao thức:** 5-fold CV, seed 123; chọn cấu hình theo MAE (USD)."
        )
        st.info(
            "Ridge và ElasticNet dùng GridSearchCV. Random Forest và LightGBM dùng RandomizedSearchCV. "
            "Mỗi fold fit preprocessing trên phần training của fold đó để tránh leakage."
        )
        try:
            tuning = load_tuning_frame(model_name)
            tuning_table(tuning)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            st.warning(f"Không đọc được CSV tuning: {exc}")
        st.markdown("**Cấu hình được chọn để refit**")
        st.json(payload["best_params"], expanded=False)

    with steps[2]:
        st.subheader("Fit cuối và lưu artifact")
        st.write(
            f"Pipeline sẽ fit trên {len(dev_idx):,} development rows. Holdout không tham gia fit hoặc preprocessing."
        )
        st.caption(
            "Artifact chứa preprocessing đã fit và estimator. File `*.pkl` bị loại khỏi Git; mỗi model được lưu riêng trên máy đang chạy app."
        )
        if st.button(
            f"Fit {model_name} và lưu model .pkl", type="primary", key="fit_save_model"
        ):
            try:
                ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
                model = make_frozen_model(model_name, payload)
                started = time.perf_counter()
                with st.spinner(
                    f"Đang fit pipeline trên {len(dev_idx):,} development rows…"
                ):
                    model.fit(X.iloc[dev_idx], y.iloc[dev_idx])
                    joblib.dump(model, path, compress=3)
                elapsed = time.perf_counter() - started
                st.session_state["workflow_last_model"] = model_name
                st.success(
                    f"Đã fit và lưu `{path.relative_to(ROOT)}` trong {elapsed:.1f} giây."
                )
            except Exception as exc:
                st.error(f"Fit/save thất bại: {exc}")
        if path.exists():
            st.caption(
                f"Artifact hiện có: `{path.relative_to(ROOT)}` · {path.stat().st_size / (1024 * 1024):.2f} MiB"
            )
        else:
            st.caption("Chưa có artifact cho model này. Bấm nút Fit & lưu để tạo.")

    with steps[3]:
        st.subheader("Nạp model và dự đoán một dòng holdout")
        if path.exists():
            st.success(f"Đã tìm thấy `{path.relative_to(ROOT)}`.")
            position = st.number_input(
                "Vị trí record holdout",
                min_value=0,
                max_value=max(0, len(test_idx) - 1),
                value=0,
                step=1,
            )
            if st.button("Nạp artifact và dự đoán", key="load_predict_model"):
                try:
                    loaded = joblib.load(path)
                    test_row = X.iloc[[test_idx[int(position)]]]
                    prediction = float(loaded.predict(test_row)[0])
                    st.session_state["workflow_prediction"] = {
                        "model": model_name,
                        "prediction": prediction,
                        "record": int(position),
                    }
                except Exception as exc:
                    st.error(f"Không nạp/dự đoán được artifact: {exc}")
            prediction = st.session_state.get("workflow_prediction")
            if prediction and prediction["model"] == model_name:
                st.metric("Dự đoán holdout · USD", currency(prediction["prediction"]))
                st.caption(
                    f"Record holdout #{prediction['record']}; giá thật không hiển thị ở bước inference."
                )
        else:
            st.info("Trước tiên tạo artifact ở bước 3.")

    with steps[4]:
        st.subheader("Đánh giá độ tin cậy và giải thích")
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "CV MAE ± SD",
            f"{currency(payload['cv_mae']['mean'])} ± {currency(payload['cv_mae']['std'])}",
        )
        col2.metric("Holdout MAE", currency(payload["test_mae"]))
        col3.metric("Holdout R²", f"{payload['test_r2']:.3f}")
        st.caption(
            "CV SD đo dao động giữa fold, không phải CI 95%. Holdout được dùng một lần để đánh giá theo protocol của nghiên cứu."
        )
        st.markdown("**So sánh cả bốn thuật toán**")
        full_table(
            metric_table(results), ["Thuật toán", "CV MAE ± SD (USD)", "Holdout MAE"]
        )
        render_explainability(model_name, payload)
        st.warning(
            "Độ tin cậy chỉ được đo trên Ames, Iowa và thời kỳ lịch sử của bộ dữ liệu; không suy rộng trực tiếp sang địa phương hay thời gian khác."
        )


render()
