#!/usr/bin/env python3
"""
Regressão Logística Binária — Implementação em Python (foco analítico)

Análise completa: estimação, interpretação de coeficientes/OR,
efeitos marginais (AME e MEM), pseudo-R², AIC/BIC, testes TRV e Wald,
Hosmer-Lemeshow, diagnóstico de resíduos e predição.

Ajuste as variáveis de configuração e execute:
    python 08_implementacao_python.py

(Parte do tutorial "Regressão Logística Binária — Análise",
 capítulos 1 a 9 na documentação. Rode junto com o script R
 equivalente na mesma pasta para comparar os resultados — ambos
 compartilham o mesmo dados.csv.)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, accuracy_score
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError

plt.rcParams.update({"figure.dpi": 130, "font.size": 11})

# ════════════════════════════════════════════════════════════
#  CONFIGURAÇÃO — ajuste apenas estas variáveis
# ════════════════════════════════════════════════════════════
CAMINHO_CSV = "dados.csv"
VARIAVEL_RESPOSTA = "y"
VARIAVEIS_PRED = ["x1", "x2"]
NOVA_OBS = {"x1": 45, "x2": 55}
LIMIAR_DECISAO = 0.5
PROPORCAO_TESTE = 0.30
SEMENTE = 42
# ════════════════════════════════════════════════════════════


def verificar_epv(y):
    """Regra dos ~10 eventos por parâmetro (Capítulo 1)."""
    n_param = len(VARIAVEIS_PRED) + 1
    minimo = 10 * n_param
    eventos = min(int(y.sum()), len(y) - int(y.sum()))

    if eventos < minimo:
        print(f"AVISO (EPV): {eventos} eventos disponíveis para {n_param} "
              f"parâmetros.")
        print(f"    Abaixo da referência didática de {minimo} eventos.")
        print("    Interprete o teste de Wald com cautela (Capítulo 5).\n")
    else:
        print(f"EPV ok: {eventos} eventos para {n_param} parâmetros — "
              "respeita a regra dos ~10.\n")


def validar_configuracao():
    colunas = [VARIAVEL_RESPOSTA] + VARIAVEIS_PRED
    if (not VARIAVEIS_PRED or len(set(colunas)) != len(colunas)
            or "y" in VARIAVEIS_PRED):
        raise ValueError("Defina preditoras distintas da resposta e do nome reservado 'y'.")
    if not (0 < PROPORCAO_TESTE < 1 and 0 <= LIMIAR_DECISAO <= 1):
        raise ValueError("Use 0 < PROPORCAO_TESTE < 1 e 0 <= LIMIAR_DECISAO <= 1.")


def criar_dados_simulados():
    """Gera dados simulados se não existir o arquivo."""
    if os.path.exists(CAMINHO_CSV):
        return
    if VARIAVEL_RESPOSTA != "y" or not set(VARIAVEIS_PRED) <= {"x1", "x2"}:
        raise ValueError("CSV ausente. A simulação só fornece y, x1 e x2.")
    print("Arquivo não encontrado — gerando dados simulados.")
    rng = np.random.default_rng(SEMENTE)
    n = 350
    x1 = rng.uniform(18, 65, n).round(1)
    x2 = rng.normal(50, 10, n).round(1)
    z = 0.07 * x1 + 0.06 * x2 - 7.0
    p = expit(z)
    y = rng.binomial(1, p, n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    df.to_csv(CAMINHO_CSV, index=False)
    print(f"  '{CAMINHO_CSV}' criado com {n} observações.\n")


def carregar_dados():
    """Carrega e valida os dados."""
    raw = pd.read_csv(CAMINHO_CSV)
    print(f"Dataset: {raw.shape[0]} linhas x {raw.shape[1]} colunas")
    print(f"Colunas: {', '.join(raw.columns)}\n")

    cols_faltando = [c for c in [VARIAVEL_RESPOSTA] + VARIAVEIS_PRED
                     if c not in raw.columns]
    if cols_faltando:
        raise ValueError(f"Colunas ausentes: {', '.join(cols_faltando)}. "
                         "Ajuste VARIAVEL_RESPOSTA e VARIAVEIS_PRED.")

    dados = raw[[VARIAVEL_RESPOSTA] + VARIAVEIS_PRED].dropna().copy()
    dados.rename(columns={VARIAVEL_RESPOSTA: "y"}, inplace=True)
    if len(dados) < len(raw):
        print(f"Removidas {len(raw) - len(dados)} linha(s) com NA.\n")
    if not dados["y"].isin([0, 1]).all():
        raise ValueError("A resposta deve conter apenas 0 e 1.")
    dados["y"] = dados["y"].astype(int)
    X = dados[VARIAVEIS_PRED]
    if (not all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
            or not np.isfinite(X.to_numpy(dtype=float)).all()):
        raise ValueError("As preditoras devem conter valores numéricos finitos.")

    N1, N0 = dados["y"].sum(), (dados["y"] == 0).sum()
    if min(N1, N0) < 2:
        raise ValueError("São necessárias pelo menos duas observações de cada classe.")
    N = len(dados)
    print(f"Classe 1: {N1} ({100*N1/N:.1f}%) | Classe 0: {N0} ({100*N0/N:.1f}%)\n")
    return dados, N1, N0, N


def analise_exploratoria(dados):
    """Gráfico exploratório: dispersão por classe + boxplots das preditoras."""
    cores = {0: "#C0392B", 1: "#27AE60"}
    rotulos = {0: "Fracasso (0)", 1: "Sucesso (1)"}

    dispersao = len(VARIAVEIS_PRED) >= 2
    n = len(VARIAVEIS_PRED) + int(dispersao)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.5))
    axes = np.atleast_1d(axes)

    if dispersao:
        x1, x2 = VARIAVEIS_PRED[:2]
        for classe, cor in cores.items():
            sub = dados[dados["y"] == classe]
            axes[0].scatter(sub[x1], sub[x2], c=cor, alpha=0.65, s=25,
                            label=rotulos[classe])
        axes[0].set(xlabel=x1, ylabel=x2, title="Dispersão por Classe")
        axes[0].legend(loc="best")

    for ax, var in zip(axes[-len(VARIAVEIS_PRED):], VARIAVEIS_PRED):
        dados.boxplot(column=var, by="y", ax=ax, grid=False)
        ax.set_title(f"Distribuição de {var}")
        ax.set_xlabel("Classe")
        ax.set_ylabel(var)

    fig.suptitle("")
    plt.tight_layout()
    plt.savefig("python_eda.png", bbox_inches="tight", dpi=150)
    plt.close()
    print("Gráfico: python_eda.png\n")


def ajustar_modelo(X_tr, y_tr):
    """Ajusta o modelo logístico via statsmodels (para inferência)."""
    X_tr_sm = sm.add_constant(X_tr, has_constant="add")
    if (len(y_tr) <= X_tr_sm.shape[1]
            or np.linalg.matrix_rank(X_tr_sm) < X_tr_sm.shape[1]):
        raise ValueError("Treino insuficiente ou preditoras constantes/colineares.")
    try:
        modelo = sm.Logit(y_tr, X_tr_sm).fit(method="newton", disp=False)
    except (np.linalg.LinAlgError, PerfectSeparationError) as erro:
        raise ValueError("Ajuste inviável. Verifique separação e colinearidade.") from erro
    if (not modelo.mle_retvals["converged"] or not np.isfinite(modelo.bse).all()
            or np.all((modelo.predict() > 0.5) == y_tr)):
        raise ValueError("Ajuste sem convergência confiável. Verifique separação.")
    print("Modelo ajustado por MV (Newton-Raphson).\n")
    print(modelo.summary(xname=["Intercepto"] + VARIAVEIS_PRED))
    print()
    return modelo


def tabela_coeficientes(modelo):
    """Tabela de coeficientes e odds ratios com IC 95%."""
    params = modelo.params
    ep = modelo.bse
    ci = np.asarray(modelo.conf_int())
    nomes = ["Intercepto"] + VARIAVEIS_PRED

    df_coef = pd.DataFrame({
        "Coeficiente": np.asarray(params).round(4),
        "Erro_Padrão": np.asarray(ep).round(4),
        "OR": np.exp(np.asarray(params)).round(4),
        "IC_2.5_OR": np.exp(ci[:, 0]).round(4),
        "IC_97.5_OR": np.exp(ci[:, 1]).round(4),
        "Valor_p": np.asarray(modelo.pvalues)
    }, index=nomes)

    # O intercepto exponenciado é uma chance de referência.
    df_coef.iloc[0, 2:5] = np.nan
    print("Tabela 1. Coeficientes e Odds Ratios com IC 95%")
    print("Interpretação: OR > 1 aumenta os odds; OR < 1 reduz os odds.")
    print("Se o IC 95% do OR excluir 1, efeito significativo (p < 0,05).\n")
    print(df_coef.to_string(na_rep="—", formatters={"Valor_p": "{:.4g}".format}))
    print()
    return df_coef


def efeitos_marginais(modelo, X_tr):
    """Efeitos marginais: AME (média nas observações) e MEM (na média)."""
    pi_hat = modelo.predict()
    media = X_tr.mean(axis=0)
    z_bar = modelo.params[0] + np.dot(media, modelo.params[1:])
    pi_bar = expit(z_bar)

    print("Efeitos Marginais")
    print("  AME = média dos efeitos nas observações | MEM = efeito na média das preditoras")
    for j, nome in enumerate(VARIAVEIS_PRED):
        beta_j = modelo.params[1 + j]
        ame = np.mean(pi_hat * (1 - pi_hat) * beta_j)
        mem = pi_bar * (1 - pi_bar) * beta_j
        print(f"  AME({nome}) = {ame:.4f} | MEM({nome}) = {mem:.4f}")
    print(f"  Probabilidade prevista na média das preditoras: pi_bar = {pi_bar:.4f}")
    print("  Derivadas para preditoras contínuas, em probabilidade por unidade.")
    print("  Multiplique por 100 para obter pontos percentuais por unidade.\n")


def medidas_ajuste(modelo, y_tr):
    """Pseudo-R² de McFadden, AIC, BIC e deviances (com gl corretos)."""
    L_star = modelo.llf
    N_tr = len(y_tr)
    N1_tr = int(y_tr.sum())
    N0_tr = N_tr - N1_tr
    L0 = N1_tr * np.log(N1_tr) + N0_tr * np.log(N0_tr) - N_tr * np.log(N_tr)

    r2_mcf = 1 - L_star / L0
    k = len(modelo.params)
    aic = -2 * L_star + 2 * k
    bic = -2 * L_star + k * np.log(N_tr)

    print("Medidas de Ajuste do Modelo")
    print(f"  L* (modelo)        = {L_star:.4f}")
    print(f"  L0 (nulo)          = {L0:.4f}")
    print(f"  Pseudo-R² McFadden = {r2_mcf:.4f}")
    print(f"  AIC                = {aic:.2f}")
    print(f"  BIC                = {bic:.2f}")

    # Deviance: graus de liberdade corretos (nulo = N-1; residual = N-k)
    print(f"  Deviance nula      = {-2 * modelo.llnull:.2f} (gl = {N_tr - 1})")
    print(f"  Deviance residual  = {-2 * modelo.llf:.2f} (gl = {N_tr - k})")
    print()


def teste_trv(modelo):
    """Teste da Razão de Verossimilhanças (global — Capítulo 5)."""
    G = 2 * (modelo.llf - modelo.llnull)
    gl = int(modelo.df_model)
    pval = stats.chi2.sf(G, df=gl)

    print("Teste da Razão de Verossimilhanças (TRV)")
    print("  H0: beta_1 = ... = beta_p = 0")
    print("  H1: existe j com beta_j != 0")
    print(f"  G (2 * delta L)   = {G:.4f}")
    print(f"  Graus de liberdade = {gl}")
    print(f"  Valor-p            = {pval:.4e}")
    decisao = "Rejeitar H0" if pval < 0.05 else "Não rejeitar H0"
    print(f"  Decisão (alpha = 0,05): {decisao}\n")
    return G, pval


def teste_wald(modelo):
    """Teste de Wald (individual — Capítulo 5)."""
    params = modelo.params
    ep = modelo.bse
    w = (params / ep) ** 2
    pw = stats.chi2.sf(w, df=1)
    nomes = ["Intercepto"] + VARIAVEIS_PRED

    df_wald = pd.DataFrame({
        "Coeficiente": np.asarray(params).round(4),
        "Erro_Padrão": np.asarray(ep).round(4),
        "W_statistic": np.asarray(w).round(4),
        "Valor_p": pw,
        "Signif": ["***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                   for p in pw]
    }, index=nomes)

    print("Teste de Wald — H0: beta_j = 0 | H1: beta_j != 0")
    print(df_wald.to_string(formatters={"Valor_p": "{:.4g}".format}))
    print("Significância: *** p < 0,001 | ** p < 0,01 | * p < 0,05\n")


def teste_hosmer_lemeshow(modelo, y_tr, g=10):
    """Teste de Hosmer-Lemeshow para qualidade do ajuste (Capítulo 4)."""
    pi_hat = modelo.predict()
    # Os limites repetidos dos quantis não devem separar riscos empatados.
    limites = np.unique(np.quantile(pi_hat, np.linspace(0, 1, g + 1)))
    grupos = np.searchsorted(limites[1:-1], pi_hat, side="left")
    ids = np.unique(grupos)
    g = len(ids)
    print("Teste de Hosmer-Lemeshow")
    if g < 3:
        print("  Teste indisponível: menos de três grupos de risco.\n")
        return

    C_hat = 0.0
    for k in ids:
        idx = grupos == k
        O1 = y_tr[idx].sum()
        E1 = pi_hat[idx].sum()
        E0 = (1 - pi_hat[idx]).sum()
        if min(E1, E0) <= 0:
            print("  Teste indisponível: frequência esperada nula.\n")
            return
        C_hat += (O1 - E1)**2 * (1 / E1 + 1 / E0)

    pval = stats.chi2.sf(C_hat, df=g - 2)
    print(f"  C_hat              = {C_hat:.4f}")
    print(f"  Graus de liberdade = {g - 2}")
    print(f"  Valor-p            = {pval:.4g}")
    print("  H0: o modelo se ajusta adequadamente")
    decisao = "Rejeitar H0 (falta de ajuste)" if pval < 0.05 else "Não rejeitar H0"
    print(f"  Decisão (alpha = 0,05): {decisao}\n")
    return C_hat, pval


def avaliar_modelo(modelo, X_te, y_te):
    """Avalia o modelo no teste (apoio preditivo, não decide a análise)."""
    prob_te = modelo.predict(sm.add_constant(X_te, has_constant="add"))
    y_pred = (prob_te >= LIMIAR_DECISAO).astype(int)
    acuracia = accuracy_score(y_te, y_pred)

    print("Desempenho no conjunto de teste (uso auxiliar):")
    print(f"  Limiar de decisão: {LIMIAR_DECISAO}")
    print(f"  Acurácia:   {acuracia:.4f} ({100*acuracia:.1f}%)")
    print(f"  Taxa de erro:  {1-acuracia:.4f} ({(1-acuracia)*100:.1f}%)\n")
    return prob_te, y_pred


def plotar_roc(y_te, prob_te):
    """Plota a curva ROC (apoio preditivo)."""
    fpr, tpr, _ = roc_curve(y_te, prob_te)
    auc_val = auc(fpr, tpr)

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.fill_between(fpr, tpr, alpha=0.15, color="#2980B9")
    ax.plot(fpr, tpr, color="#2980B9", lw=2.5, label=f"AUC = {auc_val:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Aleatório")
    ax.set_xlabel("1 - Especificidade")
    ax.set_ylabel("Sensibilidade")
    ax.set_title("Curva ROC")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig("python_roc.png", bbox_inches="tight", dpi=150)
    print("Gráfico: python_roc.png")
    print(f"AUC = {auc_val:.4f}\n")
    plt.close()


def diagnostico_residuos(modelo):
    """Diagnóstico de resíduos (Pearson, deviance, studentizados, leverage)."""
    # Cálculo explícito das fórmulas do Capítulo 4 (didático):
    y = modelo.model.endog
    eps = np.finfo(float).eps
    pi_hat = np.clip(modelo.predict(), eps, 1 - eps)
    hat = modelo.get_influence().hat_matrix_diag

    res_pearson = (y - pi_hat) / np.sqrt(pi_hat * (1 - pi_hat))
    log_prob = np.where(y == 1, np.log(pi_hat), np.log1p(-pi_hat))
    res_deviance = np.sign(y - pi_hat) * np.sqrt(-2 * log_prob)
    if np.any(hat >= 1):
        raise ValueError("Leverage unitário. Verifique observações isoladas.")
    res_student = res_pearson / np.sqrt(1 - hat)

    print("Diagnóstico de Resíduos")
    print("  Resíduos de Pearson:")
    print(f"    Min = {res_pearson.min():.3f}, Max = {res_pearson.max():.3f}")
    print(f"    Proporção |r| > 2: {100*np.mean(np.abs(res_pearson) > 2):.1f}%")
    print("  Resíduos Deviance:")
    print(f"    Min = {res_deviance.min():.3f}, Max = {res_deviance.max():.3f}")
    print(f"    Proporção |d| > 2: {100*np.mean(np.abs(res_deviance) > 2):.1f}%")
    print("  Resíduos Studentizados (Pearson / sqrt(1 - leverage)):")
    print(f"    Min = {res_student.min():.3f}, Max = {res_student.max():.3f}")
    print(f"    Proporção |rs| > 2: {100*np.mean(np.abs(res_student) > 2):.1f}% "
          "(investigar esses pontos)")
    print(f"  Leverage: média = {hat.mean():.4f} "
          f"(esperado = {len(modelo.params) / len(res_pearson):.4f})\n")


def predicao_nova_obs(modelo):
    """Predição para nova observação (apoio preditivo)."""
    if not all(var in NOVA_OBS for var in VARIAVEIS_PRED):
        print("Predição opcional omitida. Configure NOVA_OBS para as preditoras.\n")
        return
    valores = [NOVA_OBS[var] for var in VARIAVEIS_PRED]
    if not np.isfinite(np.asarray(valores, dtype=float)).all():
        raise ValueError("NOVA_OBS deve conter valores finitos.")
    nova_obs = np.array([valores], dtype=float)
    X_nova = sm.add_constant(nova_obs, has_constant="add")
    prob_nova = modelo.predict(X_nova)[0]
    classe = "Sucesso (1)" if prob_nova >= LIMIAR_DECISAO else "Fracasso (0)"

    print("Predição para nova observação (uso auxiliar):")
    for var, val in zip(VARIAVEIS_PRED, valores):
        print(f"  {var} = {val}")
    print(f"  Probabilidade: {prob_nova:.4f}")
    print(f"  Classificação: {classe}\n")
    return prob_nova


# ════════════════════════════════════════════════════════════
# EXECUÇÃO PRINCIPAL
# ════════════════════════════════════════════════════════════

def main():
    validar_configuracao()
    print("=" * 70)
    print("  REGRESSÃO LOGÍSTICA BINÁRIA — ANÁLISE (PYTHON)")
    print("=" * 70)
    print()

    # 1. Dados
    criar_dados_simulados()
    dados, N1, N0, N = carregar_dados()

    # 2. EDA
    analise_exploratoria(dados)

    # 3. Divisão treino/teste (estratificada)
    X = dados[VARIAVEIS_PRED].to_numpy(dtype=float)
    y = dados["y"].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=PROPORCAO_TESTE, random_state=SEMENTE, stratify=y
    )
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        raise ValueError("Treino e teste precisam das duas classes. Ajuste PROPORCAO_TESTE.")
    print(f"Treino: {len(y_tr)} obs. | Teste: {len(y_te)} obs.\n")

    # 3b. Checagem EPV na amostra de treino (Capítulo 1)
    verificar_epv(y_tr)

    # 4. Ajuste do modelo (statsmodels — para inferência)
    modelo_sm = ajustar_modelo(X_tr, y_tr)

    # 5. Coeficientes e OR (ANÁLISE)
    tabela_coeficientes(modelo_sm)

    # 6. Efeitos Marginais (ANÁLISE)
    efeitos_marginais(modelo_sm, X_tr)

    # 7. Medidas de Ajuste (ANÁLISE)
    medidas_ajuste(modelo_sm, y_tr)

    # 8. Teste TRV (ANÁLISE)
    teste_trv(modelo_sm)

    # 9. Teste de Wald (ANÁLISE)
    teste_wald(modelo_sm)

    # 10. Hosmer-Lemeshow (ANÁLISE - diagnóstico)
    teste_hosmer_lemeshow(modelo_sm, y_tr)

    # 11. Diagnóstico de Resíduos (ANÁLISE)
    diagnostico_residuos(modelo_sm)

    # 12. Avaliação no teste (apoio preditivo)
    prob_te, y_pred = avaliar_modelo(modelo_sm, X_te, y_te)

    # 13. Curva ROC (apoio preditivo)
    plotar_roc(y_te, prob_te)

    # 14. Predição para nova observação (apoio preditivo)
    predicao_nova_obs(modelo_sm)

    print("=" * 70)
    print("  ANÁLISE COMPLETA")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except ValueError as erro:
        sys.exit(f"Erro: {erro}")
