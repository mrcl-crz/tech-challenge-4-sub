# Previsão do preço do petróleo Brent – POSTECH Data Analytics Fase 4

Entregáveis:
- `notebook_previsao_brent.ipynb`: notebook com toda a pipeline (exploração, ADF, features, backtest, modelo final)
- `app.py` + `previsao.py` + `modelo_brent.joblib` + `brent_historico.csv` + `metricas_backtest.csv` + `requirements.txt`: aplicação Streamlit

Base: `serie_EIA366_PBRENT366.xlsx` (série completa do Ipeadata, 1987–2026)

Rodar o app: `pip install -r requirements.txt` e `streamlit run app.py`
Rodar o notebook: `pip install -r requirements_notebook.txt` (o backtest leva alguns minutos)

Deploy: subir para um repositório no GitHub e, em share.streamlit.io, criar o app apontando para `app.py`.

App publicado: https://marcelo-cruz-tech-challenge-4-sub.streamlit.app/