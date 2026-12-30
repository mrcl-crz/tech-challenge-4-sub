import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from previsao import intervalo, prever_recursivo

st.set_page_config(page_title="Previsão do Brent", page_icon="🛢️", layout="wide")


@st.cache_resource
def carregar_modelo():
    try:
        return joblib.load("modelo_brent.joblib")
    except Exception:
        # Se a versão do scikit-learn do servidor for incompatível com o arquivo salvo,
        # retreina o mesmo modelo (Random Forest) a partir do histórico.
        from sklearn.ensemble import RandomForestRegressor
        from previsao import montar_dataset
        hist = pd.read_csv("brent_historico.csv", parse_dates=["data"]).set_index("data")["preco"]
        X, y = montar_dataset(hist)
        m = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=20,
                                  random_state=0, n_jobs=1).fit(X, y)
        sig = float(np.log(hist).diff().dropna().iloc[-60:].std())
        return {"modelo": m, "sigma_diario": sig}


@st.cache_data
def carregar_historico():
    df = pd.read_csv("brent_historico.csv", parse_dates=["data"])
    return df.set_index("data")["preco"]


@st.cache_data
def carregar_metricas():
    return pd.read_csv("metricas_backtest.csv")


artefato = carregar_modelo()
modelo = artefato["modelo"]
sigma = artefato["sigma_diario"]
preco = carregar_historico()
metricas = carregar_metricas()

st.title("🛢️ Previsão do preço do petróleo Brent (US$/barril)")
st.caption("Fonte: Ipeadata / EIA (série EIA366_PBRENT366, 1987–2026). Modelo: Random Forest sobre retornos "
           "logarítmicos defasados e indicadores de volatilidade. Ferramenta de apoio à decisão, não garantia de preço futuro.")

with st.sidebar:
    st.header("Parâmetros")
    horizonte = st.slider("Horizonte da previsão (dias úteis)", 1, 30, 10)
    janela = st.slider("Dias de histórico no gráfico", 30, 400, 120, step=10)
    mostrar_banda = st.checkbox("Mostrar banda de incerteza (~95%)", value=True)
    mostrar_naive = st.checkbox("Mostrar referência Naive (último preço)", value=True)

previsao = prever_recursivo(modelo, preco, horizonte)
inf, sup = intervalo(previsao, sigma)

ultimo = preco.iloc[-1]
final = previsao.iloc[-1]
c1, c2, c3 = st.columns(3)
c1.metric(f"Último preço ({preco.index[-1]:%d/%m/%Y})", f"US$ {ultimo:,.2f}")
c2.metric(f"Previsão em {horizonte} dia(s) útil(eis)", f"US$ {final:,.2f}", f"{(final / ultimo - 1) * 100:+.1f}%")
c3.metric("Faixa ~95% no horizonte", f"{inf.iloc[-1]:,.0f} – {sup.iloc[-1]:,.0f}")

aba1, aba2, aba3 = st.tabs(["Previsão", "Histórico", "Sobre o modelo"])

with aba1:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(preco.iloc[-janela:], label="Histórico")
    ax.plot(previsao, color="tab:red", marker="o", markersize=3, label="Previsão")
    if mostrar_naive:
        ax.hlines(ultimo, preco.index[-1], previsao.index[-1], colors="gray", linestyles=":", label="Naive (último preço)")
    if mostrar_banda:
        ax.fill_between(previsao.index, inf, sup, color="tab:red", alpha=0.2, label="Banda ~95%")
    ax.set_ylabel("US$ por barril")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    tabela = pd.DataFrame({"Previsão (US$)": previsao.round(2),
                           "Limite inferior": inf.round(2),
                           "Limite superior": sup.round(2)})
    tabela.index = tabela.index.strftime("%d/%m/%Y")
    st.dataframe(tabela, width="stretch")
    st.download_button("Baixar previsão (CSV)", tabela.to_csv().encode("utf-8"), "previsao_brent.csv", "text/csv")

with aba2:
    st.line_chart(preco.iloc[-janela:])
    anual = preco.resample("YE").agg(["mean", "min", "max"]).round(1)
    anual.index = anual.index.year
    anual.columns = ["Média", "Mínimo", "Máximo"]
    st.dataframe(anual.tail(15), width="stretch")

with aba3:
    st.markdown("""
**Pipeline:** log do preço → retorno diário → features (10 defasagens, média e volatilidade de 5 e 20 dias,
desvio em relação às médias móveis de 10 e 30 dias) → Random Forest → previsão recursiva dia a dia.
A banda de incerteza usa a volatilidade dos últimos 60 dias e cresce com a raiz do horizonte.

**Validação:** backtest temporal de ~4 anos (201 origens semanais, de dez/2022 a dez/2026), com re-treino a cada
60 dias úteis, comparando o Random Forest com o ARIMA(1,1,1) e com o baseline *Naive* ("preço de amanhã = preço de hoje").
Erro médio absoluto, em US$, por horizonte (dias úteis):
""")
    ordem = ["Naive", "ARIMA(1,1,1)", "Random Forest"]
    mae = metricas.pivot(index="modelo", columns="horizonte_dias", values="MAE")
    mae = mae.reindex([m for m in ordem if m in mae.index] + [m for m in mae.index if m not in ordem])
    st.dataframe(mae, width="stretch")
    st.markdown("""
**O que isso significa:** os três modelos têm erros praticamente iguais (diferenças de centavos). O Random Forest
ficou em empate técnico com o Naive em todos os horizontes e foi escolhido por usar mais informação (tendência e
volatilidade recentes) e por ser simples de implantar. O valor do app está na previsão estável e na **banda de
incerteza**, que mostra a faixa plausível de preços.

**Limitações:** preço de petróleo é muito difícil de prever só com o histórico de preços. O erro cresce com o
horizonte e foi bem maior em 2026, ano de choque de preços. Datas futuras consideram apenas dias úteis, sem feriados.
""")
