import pandas as pd
import streamlit as st

from app.shared import (
    MODELS,
    ROOT,
    full_table,
    load_results,
    load_tuning_frame,
    metric_table,
    page_hero,
    render_explainability,
    scope_notice,
    tuning_table,
)


def render():
    results = load_results()
    page_hero(
        "03 · MODELING & EVALUATION",
        "Bốn thuật toán, cùng cách đánh giá",
        "Đọc metric trên cùng giao thức trước khi kết luận. Mở từng thuật toán để hiểu cơ chế, siêu tham số và cách diễn giải.",
        "5-FOLD",
    )
    scope_notice()
    if not results:
        st.error(
            "Chưa có kết quả JSON trong results/. Hãy hoàn tất các script training trước."
        )
        return

    st.subheader("Bảng kết quả thực nghiệm")
    full_table(
        metric_table(results), ["Thuật toán", "CV MAE ± SD (USD)", "Holdout MAE"]
    )
    st.caption(
        "CV MAE ± SD trên development (2.344 dòng); holdout metrics trên 586 dòng, USD gốc. Không dùng SD làm khoảng tin cậy 95%."
    )

    left, right = st.columns([0.9, 1.1])
    with left:
        model_name = st.selectbox(
            "Khám phá thuật toán", list(results.keys()), key="modeling_selected"
        )
    payload = results[model_name]
    details = MODELS[model_name]
    with right:
        st.markdown(f"**{details['type']}**")

    a, b, c, d = st.columns(4)
    a.metric("CV MAE", f"${payload['cv_mae']['mean']:,.0f}")
    b.metric("CV độ lệch chuẩn", f"${payload['cv_mae']['std']:,.0f}")
    c.metric("Holdout MAE", f"${payload['test_mae']:,.0f}")
    d.metric("Holdout R²", f"{payload['test_r2']:.3f}")

    st.subheader(f"{details['title']}: cơ chế và tiền xử lý")
    st.write(details["intuition"])
    st.info(details["preprocessing"])
    st.markdown("**Cấu hình đã chọn trên development CV**")
    st.json(payload.get("best_params", {}), expanded=False)

    fold_scores = payload.get("cv_table", {}).get("mae", {}).get("per_fold", [])
    if fold_scores:
        st.subheader("Dao động MAE giữa các fold")
        fold_frame = pd.DataFrame(
            {
                "Fold": [f"Fold {i + 1}" for i in range(len(fold_scores))],
                "MAE (USD)": fold_scores,
            }
        ).set_index("Fold")
        st.bar_chart(fold_frame, color="#365a49", height=250)

    render_explainability(model_name, payload)

    st.subheader("Dấu vết tuning trong CSV")
    try:
        tuning = load_tuning_frame(model_name)
        tuning_table(tuning)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        st.warning(f"Chưa đọc được tuning CSV mới: {exc}")

    st.subheader("So sánh sau tuning")
    st.dataframe(pd.DataFrame(payload["tuned_comparison"]), hide_index=True)
    st.subheader("Feature engineering ablation")
    ablation = payload["feature_ablation"]["results"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "mode": mode,
                    "CV MAE": scores["mae"]["mean"],
                    "SD": scores["mae"]["std"],
                }
                for mode, scores in ablation.items()
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Giữ nguyên hyperparameter và target transformation; chỉ thay đổi feature mode."
    )
    with st.expander("Target transformation comparison"):
        st.json(payload["target_transform_ablation"])
        st.caption(
            "ElasticNet tuning regularization riêng theo target; các mô hình khác giữ hyperparameter cố định."
        )

    if model_name in ("Ridge", "ElasticNet"):
        import json

        audit_path = ROOT / "results/audit/model_audit.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))["models"].get(
                model_name.lower()
            )
            if (
                audit
                and "range_guard" in audit
                and audit.get("stored_test", {}).get("mae") == payload["test_mae"]
            ):
                with st.expander(
                    "Kiểm tra ngoại suy: train-range guard", expanded=True
                ):
                    rows = []
                    for label, result in [
                        ("Gốc", audit),
                        ("Giới hạn theo training fold", audit["range_guard"]),
                    ]:
                        rows.append(
                            {
                                "Cấu hình": label,
                                "CV R²": result["cv_mean"]["r2"],
                                "Fold 3 R²": result["cv"][2]["r2"],
                                "Holdout R²": result["test"]["r2"],
                                "CV MAE (USD)": result["cv_mean"]["mae"],
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), hide_index=True)
                    st.caption(
                        "Thí nghiệm độ nhạy hậu nghiệm: giới hạn từng đặc trưng số theo min–max của training fold, giữ mọi mẫu và cấu hình gốc. Không phải holdout độc lập mới."
                    )


render()
