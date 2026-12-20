# 6. Da Teoria ao Código — Hora do Show 💻

> Os capítulos 1–5 deram a teoria; os scripts
> [R](./07_implementacao_r.R) e [Python](./08_implementacao_python.py)
> fazem a viagem inteira de ponta a ponta. Este capítulo é o **mapa do
> tesouro**: como a teoria vira código, o que observar na saída e como
> brincar com os dados sem quebrar nada.

🎯 **Neste capítulo:**

- o roteiro completo de análise dentro dos scripts;
- o **mapa teoria ↔ código** (função por função);
- leitura guiada de uma saída real (dados simulados, semente 42);
- experimentos para treinar seu olhar;
- erros comuns de execução (e como fugir deles).

---

## 6.1 O Roteiro da Análise 🗺️

Ambos os scripts executam a mesma jornada do [Capítulo 1](./01_introducao.md):

```
 1. Criar dados simulados (se não existirem)   → dados.csv
 2. Carregar e validar (colunas, NAs, classes)
 3. Análise exploratória (gráficos)
 4. Dividir treino/teste (70/30, estratificado)
 4b. Regra EPV — eventos por parâmetro         → cap. 1
 5. Ajustar o modelo (MV)                        → cap. 3
 6. Coeficientes e OR com IC 95%                 → cap. 2
 7. Efeitos marginais (AME e MEM)                → cap. 2
 8. Pseudo-R², AIC, BIC, deviance                → cap. 4
 9. TRV global                                   → cap. 5
10. Wald individual                              → cap. 5
11. Hosmer-Lemeshow                              → cap. 4
11b. Diagnóstico de resíduos                   → cap. 4
12. Avaliação no teste (auxiliar: acurácia)
13. Curva ROC / AUC (auxiliar)
14. Predição para nova observação (auxiliar)
```

> 💡 **Sacada:** os passos **6–11 são a análise** (o veredito). Os passos
> **12–14 são apoio** — ajudam a contar a história, mas não decidem.

---

## 6.2 Mapa Teoria ↔ Código 🧭

| Conceito | Capítulo | R (função) | Python (função) |
|:---|:---:|:---|:---|
| Dados simulados | — | `criar_dados_simulados()` | `criar_dados_simulados()` |
| Validação dos dados | — | `carregar_dados()` | `carregar_dados()` |
| Regra EPV (10 eventos/parâmetro) | 1 | `verificar_epv()` | `verificar_epv()` |
| Exploração | 1 | `analise_exploratoria()` | `analise_exploratoria()` |
| Divisão treino/teste | — | `dividir_dados()` | `train_test_split(...)` |
| Ajuste por MV | 3 | `glm(family = binomial)` | `sm.Logit(...).fit(method="newton")` |
| Coeficientes + OR + IC | 2, 5 | `tabela_coeficientes()` | `tabela_coeficientes()` |
| Efeitos marginais (AME e MEM) | 2 | `efeitos_marginais()` | `efeitos_marginais()` |
| Pseudo-R², AIC, BIC, deviance | 4 | `medidas_ajuste()` | `medidas_ajuste()` |
| TRV global | 5 | `teste_trv()` | `teste_trv()` |
| Wald individual | 5 | `teste_wald()` | `teste_wald()` |
| Hosmer-Lemeshow | 4 | `teste_hosmer_lemeshow()` | `teste_hosmer_lemeshow()` |
| Resíduos (Pearson, deviance, studentizado) | 4 | `diagnostico_residuos()` | `diagnostico_residuos()` |
| ROC / AUC | 4 | `plotar_roc()` (`pROC`) | `plotar_roc()` (`sklearn`) |
| Nova observação | — | `predicao_nova_obs()` | `predicao_nova_obs()` |

**Para executar:**

```bash
# R
Rscript 07_implementacao_r.R

# Python
python 08_implementacao_python.py
```

O primeiro script cria `dados.csv` se o arquivo estiver ausente. O segundo
reutiliza os dados. **A mesma semente em R e Python pode selecionar
linhas diferentes** para o treino. Compare os totais das classes no CSV
e interprete as estimativas levando em conta essa diferença. O teste em
`tests/test_modelos.py` compara os ajustes nas mesmas linhas.

## 6.3 Leitura Guiada de uma Saída Real 📖

Para reproduzir os números abaixo, rode **Python primeiro** em uma
pasta sem `dados.csv`, com a configuração original e semente 42.
Se já tiver dados, preserve o arquivo e use uma pasta de trabalho nova.

**① Dados:** 350 observações · Classe 1: **102 (29,1%)** · Treino: 245 ·
Teste: 105.
O treino tem 71 eventos para três parâmetros, acima da referência
didática de 30. Essa contagem por si só não garante estimativas estáveis.

**② Coeficientes e OR (o coração da análise):**

| Variável | Coeficiente | Erro-padrão | OR | IC 95% do OR |
|:---|---:|---:|---:|---:|
| Intercepto | −7,3786 | 1,1603 | — | — |
| x1 | +0,0724 | 0,0127 | 1,0751 | [1,0486; 1,1022] |
| x2 | +0,0660 | 0,0170 | 1,0682 | [1,0332; 1,1044] |

Mantendo x2 fixo, uma **unidade a mais em x1** multiplica os odds por **1,075**
(+7,5%). O IC não contém 1 → efeito significativo. O mesmo vale para x2
(+6,8%).

**③ Efeitos marginais:** AME(x1) ≈ 0,0118 e AME(x2) ≈ 0,0107 → a
inclinação média para x1 é de aproximadamente **1,2 pontos percentuais
por unidade**. Para comparação, os scripts
também reportam o MEM: MEM(x1) ≈ 0,0133 e MEM(x2) ≈ 0,0121 (avaliados em
$\pi(\bar{\mathbf{x}}) = 0{,}2423$). O OR diz "multiplica"; o efeito
marginal diz "quanto na prática".

**④ Medidas de ajuste:** McFadden = 0,1789 (redução de 17,89% na log-verossimilhança negativa em relação ao nulo), AIC = 248,21,
BIC = 258,71, deviance nula 294,96 (gl = 244) → residual 242,21 (gl =
242). *(O gl da deviance nula é N−1; o da residual é N−k — cuidado para
não confundir com o "gl = 2" do modelo, que é o número de preditoras.)*

**⑤ TRV:** $G$ = 52,75, gl = 2, p = 3,5×10⁻¹² → **rejeitar $H_0$**: o
bloco de preditoras é globalmente significativo.

**⑥ Wald:** x1: $W$ = 32,37, x2: $W$ = 15,05 → ambos os
coeficientes significativos individualmente.

**⑦ Hosmer-Lemeshow:** $\hat{C}$ = 5,1847, gl = 8, p = 0,7377 → **não
rejeitar $H_0$**: sem evidência de falta de ajuste.

**⑧ Resíduos:** ~6,5% com $|r| > 2$ (Pearson), ~4,5% (deviance) e ~6,5%
nos studentizados. Examine esses casos e procure padrões antes de
concluir que algum dado está errado.

**⑨ Apoio preditivo.** Com limiar de 0,5, a acurácia é 73,3% no teste.
Prever sempre a classe 0 acertaria 74 dos 105 casos (70,5%). A AUC de
0,6979 resume a ordenação dos escores ao longo dos limiares.

**⑩ Nova observação (x1=45, x2=55):** $\hat{\pi}$ = 0,3790 → classifica
como Fracasso (0). *(O script usa o modelo ajustado na amostra de
treino — o mesmo procedimento do R. Lembre: prever a classe é uso
auxiliar; o que a análise entrega são os efeitos e seus ICs.)*

---

## 6.4 O que o Seu Bento Descobriu ☕ (interpretação narrativa)

1. **Associação.** O TRV indica que ao menos uma preditora contribui
   para o ajuste. Os testes de Wald apontam associações individuais.
2. **Direção e magnitude.** Os dois coeficientes são positivos. Perto
   dos perfis observados, as inclinações médias são de aproximadamente
   1,18 pp por unidade de x1 e 1,07 pp por unidade de x2.
3. **Limites.** O teste de Hosmer-Lemeshow não detectou falta de ajuste
   nos grupos avaliados. Ainda vale examinar os resíduos. As relações
   vêm da simulação e não demonstram causalidade em clientes reais.

---

## 6.5 Experimentos para Treinar o Olhar 🧪

| Experimento | O que muda? | O que observar? |
|:---|:---|:---|
| `SEMENTE <- 123` | Sorteio do treino e, se o CSV for novo, a simulação | As estimativas mudam de sentido? |
| `n <- 2000` no gerador | Amostra maior | Os erros-padrão tendem a diminuir? |
| `n <- 50` no gerador | Poucos eventos | Observe o alerta de EPV e eventuais problemas de separação |
| `z <- 0.12*(x1-42) + 0.10*(x2-50) - 1` | Inclinações maiores | Compare OR e AME, observando a distribuição de probabilidades |
| `LIMIAR_DECISAO <- 0.3` | Limiar de classificação | A acurácia pode mudar. A AUC e o ajuste ficam iguais |
| Usar apenas `x1` | Modelo com uma preditora | Compare AIC e coeficientes, mantendo as mesmas linhas |
| Rodar R e Python na mesma pasta | Mesmo CSV e divisões possivelmente diferentes | Compare totais e estimativas |

Nos exemplos em Python, use `=` no lugar de `<-`. Para testar o gerador,
use uma pasta sem CSV anterior.

---

## 6.6 Erros Comuns de Execução 🚑

1. **Pacotes ausentes.** O R tenta instalar `readr`, `dplyr`, `tidyr`,
   `ggplot2`, `pROC`, `broom` e `gridExtra` pelo CRAN. No Python, rode
   `python -m pip install -r requirements.txt` na raiz do projeto.
2. **Arquivo existente.** Mudar o gerador preserva o conteúdo de
   `dados.csv`. Use outra pasta ou um caminho novo para a simulação.
3. **Colunas erradas:** o script exige as colunas configuradas em
   `VARIAVEL_RESPOSTA` e `VARIAVEIS_PRED` — ajuste as constantes no topo
   do arquivo (configuração centralizada).
4. **Preditoras próprias.** Use colunas numéricas finitas e resposta
   0 ou 1. Os scripts removem linhas incompletas nas colunas escolhidas.
   Ajuste `NOVA_OBS` com valores nomeados para a previsão adicional.
5. **Poucos eventos ou separação.** Confira a distribuição por classe
   e as preditoras. Uma amostra pequena pode comprometer a inferência
   mesmo que o ajuste tenha convergido.

---

## ✅ Para levar

- Teoria e código caminham juntos: cada função dos scripts corresponde
  a uma seção dos capítulos 1–5.
- A saída tem três camadas: **efeitos (OR/AME)**, **significância
  (TRV/Wald/IC)** e **ajuste (McFadden/H-L)** — leia as três.
- Os scripts são brinquedos didáticos: mexa nas constantes e veja a
  teoria acontecer.

---
**Anterior:** [5. Testes de Hipóteses](./05_testes.md) |
**Próximo:** [9. Glossário e Cola Rápida](./09_glossario.md) |
(**Scripts:** [R](./07_implementacao_r.R) \| [Python](./08_implementacao_python.py))
