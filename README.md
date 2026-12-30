# 🛢️ Previsão do preço do petróleo Brent

Projeto da **Prova Substitutiva – POSTECH Data Analytics (Fase 4)**: um modelo preditivo para o preço do petróleo Brent (US$/barril), publicado em uma aplicação web com Streamlit para apoiar a tomada de decisão.

## 🚀 Aplicação publicada

[![Abrir o app no Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)]([https://SEU-APP.streamlit.app](https://marcelo-cruz-tech-challenge-4-sub.streamlit.app/))

👉 **https://marcelo-cruz-tech-challenge-4-sub.streamlit.app/**

## 📊 O que foi feito

1. Carga dos dados (Ipeadata / EIA, série diária do Brent)
2. Análise exploratória
3. Retornos logarítmicos e teste de estacionariedade (ADF)
4. Criação das features
5. Backtest temporal com Naive, ARIMA e Random Forest
6. Escolha do modelo e previsão com banda de incerteza
7. Aplicação em Streamlit e deploy

## 🗂️ Estrutura do repositório

```
├── app.py                          # aplicação Streamlit
├── previsao.py                     # features e previsão recursiva (usadas pelo app)
├── modelo_brent.joblib             # modelo treinado
├── brent_historico.csv             # histórico usado pelo app
├── metricas_backtest.csv           # resultado do backtest exibido no app
├── notebook_previsao_brent.ipynb   # pipeline completa de construção do modelo
├── serie_EIA366_PBRENT366.xlsx     # base original do Ipeadata
├── requirements.txt                # dependências do app
└── requirements_notebook.txt       # dependências adicionais do notebook
```

## 💻 Como rodar localmente

**App**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Notebook** (o backtest leva alguns minutos)

```bash
pip install -r requirements_notebook.txt
jupyter notebook notebook_previsao_brent.ipynb
```

## 🛠️ Tecnologias

Python · pandas · NumPy · scikit-learn · statsmodels · matplotlib · Streamlit

---

*Projeto acadêmico, não constitui recomendação de investimento.*
**Autor:** Marcelo Cruz · POSTECH – Data Analytics
