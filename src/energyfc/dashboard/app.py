"""Streamlit monitoring dashboard for the day-ahead forecaster.

Run with:
    streamlit run src/energyfc/dashboard/app.py

All Streamlit calls live inside main() so the module imports cleanly (the pure
figure/data helpers are tested without a Streamlit runtime).
"""
from __future__ import annotations

from energyfc.config import REPO_ROOT
from energyfc.dashboard import data as D
from energyfc.dashboard import figures as F

NOMINAL = 0.80


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="energy-forecast-pt", layout="wide")
    st.title("energy-forecast-pt — monitorização de previsão day-ahead")

    artifacts, is_demo = D.get_backtests(REPO_ROOT / "data")
    if is_demo:
        st.warning(
            "A mostrar dados de DEMONSTRAÇÃO (sintéticos). Corre "
            "`python scripts/run_backtests.py` após `make pull && make features` "
            "para ver os resultados reais do MIBEL."
        )

    targets = list(artifacts.keys())
    target = st.sidebar.selectbox("Alvo", targets, index=0)
    last_n = st.sidebar.slider("Janela do gráfico (horas)", 48, 24 * 21, 168, step=24)
    entry = artifacts[target]

    tab_fc, tab_acc, tab_cal, tab_val = st.tabs(
        ["Previsão", "Precisão", "Calibração", "Valor"]
    )

    with tab_fc:
        if "quantile" in entry:
            st.plotly_chart(
                F.fan_chart(entry["quantile"], last_n=last_n, title=f"{target}: previsão vs real"),
                width='stretch',
            )
        else:
            st.info("Sem previsões probabilísticas para este alvo.")

    with tab_acc:
        if "point" in entry:
            fig, skill = F.per_horizon_skill(entry["point"])
            st.metric("Skill global vs seasonal-naive", f"{skill:+.1%}")
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("Sem previsões pontuais para este alvo.")

    with tab_cal:
        if "quantile" in entry:
            q = entry["quantile"]
            cov = ((q["y_true"] >= q["lower"]) & (q["y_true"] <= q["upper"])).mean()
            c1, c2 = st.columns(2)
            c1.metric("Cobertura empírica", f"{cov:.1%}", f"nominal {NOMINAL:.0%}")
            tests = F.calibration_table(q, NOMINAL)
            verdict = "FALHA" if tests.loc["christoffersen_cc", "reject_95"] else "ok"
            c2.metric("Teste de calibração (Christoffersen)", verdict)
            st.plotly_chart(F.coverage_by_horizon(q, NOMINAL), width='stretch')
            st.caption("Testes de calibração (Kupiec / Christoffersen):")
            st.dataframe(tests, width='stretch')
        else:
            st.info("Sem intervalos para avaliar.")

    with tab_val:
        price = artifacts.get("price", {}).get("quantile")
        prod_target = "wind" if "wind" in artifacts else ("solar" if "solar" in artifacts else None)
        prod = artifacts.get(prod_target, {}).get("point") if prod_target else None
        if price is not None and prod is not None:
            k = F.value_kpis(prod, price)
            st.caption(f"Receita de um produtor ({prod_target}) face ao preço previsto:")
            c1, c2, c3 = st.columns(3)
            c1.metric("Capture price (€/MWh)", f"{k['capture_price']:.1f}")
            c2.metric("Receita (mediana, €)", f"{k['revenue_median']:,.0f}")
            c3.metric("CFaR proxy (€)", f"{k['cfar_proxy']:,.0f}")
            st.caption(
                "CFaR proxy = receita mediana − receita ao preço P10 (visão de downside; "
                "a versão rigorosa usa a dependência conjunta produção-preço via cópula)."
            )
        else:
            st.info("Precisa de previsões de produção e de preço para os KPIs de valor.")


if __name__ == "__main__":
    main()
