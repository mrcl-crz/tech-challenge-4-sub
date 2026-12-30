"""Funções compartilhadas entre o notebook e o app Streamlit.

Mantê-las em um único módulo garante que o treino (notebook) e a
inferência (app) usem exatamente as mesmas features.
"""
import numpy as np
import pandas as pd

N_LAGS = 10
JANELA_MAX = 60   # as features olham no máximo ~31 dias para trás; 60 dá folga


def carregar_dados(caminho):
    """Lê o Excel baixado do Ipeadata e devolve Series diária ordenada (só dias com cotação)."""
    df = pd.read_excel(caminho, sheet_name="Valores")
    df.columns = ["data", "preco"]
    df["data"] = pd.to_datetime(df["data"])
    df = df.dropna().drop_duplicates("data").sort_values("data")
    return df.set_index("data")["preco"].astype(float)


def montar_features(logp: pd.Series) -> pd.DataFrame:
    """Features calculadas a partir do log do preço (só usa o passado)."""
    r = logp.diff()
    X = pd.DataFrame(index=logp.index)
    for k in range(N_LAGS):
        X[f"ret_lag{k}"] = r.shift(k)
    for j in (5, 20):
        X[f"ret_media_{j}"] = r.rolling(j).mean()
        X[f"ret_vol_{j}"] = r.rolling(j).std()
    for j in (10, 30):
        X[f"desvio_mm_{j}"] = logp - logp.rolling(j).mean()
    return X


def montar_dataset(preco: pd.Series):
    """X_t (info até t) -> y_t = retorno logarítmico de t para t+1."""
    logp = np.log(preco)
    X = montar_features(logp)
    y = logp.shift(-1) - logp
    base = pd.concat([X, y.rename("alvo")], axis=1).dropna()
    return base.drop(columns="alvo"), base["alvo"]


def prever_recursivo(modelo, preco: pd.Series, horizonte: int, datas_futuras=None):
    """Previsão recursiva de `horizonte` dias úteis à frente (preço em US$).

    Só as últimas JANELA_MAX observações entram no cálculo das features
    (o resultado é idêntico ao uso da série inteira, porém muito mais rápido).
    """
    logp = np.log(preco.iloc[-JANELA_MAX:].copy())
    if datas_futuras is None:
        datas_futuras = pd.bdate_range(preco.index[-1] + pd.Timedelta(days=1), periods=horizonte)
    preds = []
    for d in datas_futuras:
        x = montar_features(logp).iloc[[-1]]
        ret = float(modelo.predict(x)[0])
        novo = logp.iloc[-1] + ret
        logp.loc[d] = novo
        preds.append(np.exp(novo))
    return pd.Series(preds, index=datas_futuras, name="previsao")


class ModeloNaive:
    """Baseline: retorno esperado = 0 (preço de amanhã = preço de hoje)."""
    def predict(self, X):
        return np.zeros(len(X))


class ModeloMediaRetornos:
    """Baseline: retorno esperado = média dos últimos 20 retornos (deriva)."""
    def predict(self, X):
        return X["ret_media_20"].values


def intervalo(previsao: pd.Series, sigma_diario: float, z: float = 1.96):
    """Banda de incerteza que cresce com a raiz do horizonte (passeio aleatório)."""
    h = np.arange(1, len(previsao) + 1)
    fator = np.exp(z * sigma_diario * np.sqrt(h))
    return previsao / fator, previsao * fator
