# 1. Introdução — O Caso do Vale-Café ☕

> **A história que nos acompanha:** o Seu Bento, dono de uma cafeteria,
> quer descobrir se a idade e o consumo dos clientes estão associados ao
> recebimento de um vale-café. Na simulação, cada cliente participa de
> um sorteio independente e pode ganhar um vale ($Y=1$) ou ficar sem ele
> ($Y=0$). Vários clientes podem ganhar no mesmo mês.

O modelo estima associações condicionais. Para afirmar que uma mudança
no consumo **causaria** uma mudança na chance de ganhar, precisaríamos
de hipóteses adicionais sobre como os dados foram obtidos.

🎯 **Neste capítulo você vai aprender:**

- quais são as limitações da regressão linear com resposta binária;
- o que significa "analisar" (e não "predizer") com regressão logística;
- as suposições do modelo e quando ele pode ser usado;
- o fluxo completo de uma análise.

---

## 1.1 Por que não usar regressão linear? 🚫

Quando a variável resposta $Y$ é **binária** — assume apenas os valores
$0$ (fracasso, ausência) e $1$ (sucesso, presença) — a regressão linear
ordinária (OLS) apresenta **três problemas fundamentais**:

| # | Problema | Descrição |
|:---:|:---|:---|
| 1️⃣ | **Previsões fora de [0,1]** | $\hat{y} = \mathbf{x}^\top\boldsymbol{\beta}$ pode assumir qualquer valor real. O modelo "vaza" probabilidade: pode prever $-0{,}3$ ou $1{,}4$ — impossível para uma probabilidade |
| 2️⃣ | **Heterocedasticidade estrutural** | $Y \mid \mathbf{x} \sim \text{Bernoulli}(p(\mathbf{x}))$, logo $\text{Var}(Y \mid \mathbf{x}) = p(\mathbf{x})(1-p(\mathbf{x}))$ depende de $\mathbf{x}$. A variância muda com o nível de $p$ — o modelo vive "tremendo" |
| 3️⃣ | **Erros não normais** | Para cada perfil, $Y-p(\mathbf{x})$ só pode assumir dois valores. A inferência exata baseada em erros normais não se aplica. |

É possível estimar um modelo linear de probabilidade por MQO e usar
erros-padrão robustos em amostras grandes. As previsões desse modelo
ainda podem sair do intervalo permitido.

💡 **Sacada:** o problema de fundo é que $Y$ não vive em uma reta — ela
vive entre duas "paredes" (0 e 1). A solução é modelar a
**probabilidade condicional** $\pi(\mathbf{x}) = P(Y=1 \mid \mathbf{x})$
por uma função que mapeie $\mathbb{R} \to (0,1)$: a **sigmoide
logística** (a tal "porta que abre devagar", que conheceremos no
[Capítulo 2](./02_modelo_logistico.md)).

---

## 1.2 O que significa "analisar"? 🔍

Diferentemente de problemas de **predição** (classificar novos casos,
campeonato de acurácia), a **análise** de regressão logística responde
a quatro perguntas:

1. **Quais variáveis apresentam associação significativa** sobre a ocorrência
   do evento? *(Teste de Wald e TRV — Capítulo 5)*
2. **Qual a magnitude e direção** desse efeito? *(Odds Ratio e efeitos
   marginais — Capítulo 2)*
3. **O modelo se ajusta adequadamente** aos dados? *(Pseudo-R²,
   Hosmer-Lemeshow, resíduos — Capítulo 4)*
4. **Qual a incerteza** das estimativas? *(Intervalos de confiança e
   erros-padrão — Capítulos 2 e 5)*

⚠️ **Cilada:** se alguém te pedir apenas "a acurácia do modelo", você
está sendo arrastado para o território da predição. A acurácia serve de
apoio; o veredito da análise vem dos testes e dos intervalos.

---

## 1.3 Suposições do Modelo 📜

A regressão logística binária é parcimoniosa nas exigências — mas não
dispensa o contrato de locação:

1. **Resposta binária:** $Y_i \in \{0,1\}$.
2. **Independência:** as observações são independentes entre si.
3. **Linearidade no logit:** $\text{logit}(\pi_i) = \mathbf{x}_i^\top\boldsymbol{\beta}$
   é linear nos parâmetros.
4. **Ausência de multicolinearidade severa:** as preditoras não são
   cópias umas das outras.
5. **Ausência de separação completa ou quase completa.** Se uma
   combinação das preditoras separa as classes, os coeficientes de
   máxima verossimilhança podem divergir.

**Tamanho da amostra.** Os scripts comparam o tamanho da classe menos
frequente no treino com dez vezes o número de parâmetros, incluindo o
intercepto. Usamos essa adaptação conservadora da regra EPV como alerta.
A estabilidade depende também da distribuição e da correlação das
preditoras. [Van Smeden et al. (2016)](https://doi.org/10.1186/s12874-016-0267-3)
discutem as limitações de um corte fixo.

> ✅ **Boa notícia:** diferente da regressão linear, a logística **não**
> exige normalidade dos resíduos, homocedasticidade, nem linearidade na
> escala original. A resposta é binária e o tratamento é outro.

---

## 1.4 Aplicações Típicas em Análise 🗺️

| Área | Pergunta analítica |
|:---|:---|
| 🏥 **Medicina** | Qual o efeito de um tratamento sobre a probabilidade de cura, ajustando por confundidores? |
| 💼 **Economia** | Qual o impacto de cada ano de escolaridade na probabilidade de estar empregado? |
| 🦠 **Epidemiologia** | Qual o odds ratio de exposição a um fator de risco, controlando por covariáveis? |
| 🏛️ **Ciências sociais** | Variáveis demográficas afetam a probabilidade de um comportamento? |

---

## 1.5 Fluxo da Análise 🧭

O roteiro da jornada — cada etapa vira um capítulo:

```
                    Dados
                      │
                      ▼
        ┌── 1. Análise exploratória
        ┌── 2. Especificação do modelo
        ┌── 3. Estimação (MV)                       [Capítulo 3]
        ┌── 4. Interpretação: coeficientes / OR     [Capítulo 2]
        ┌── 5. Testes de hipóteses (Wald, TRV)      [Capítulo 5]
        ┌── 6. Avaliação do ajuste (pseudo-R², AIC)  [Capítulo 4]
        ┌── 7. Diagnóstico (resíduos, H-L)          [Capítulo 4]
        └── 8. Conclusões analíticas
```

---

## 🧪 Teste seu radar (respostas no fim)

1. Você prevê probabilidade de 1,4 para um cliente com regressão linear. O que há de
   errado? *(Dica: probabilidade tem barreiras.)*
2. A regressão logística exige resíduos normais? *(Sim / Não)*
3. Que referência de eventos por parâmetro os scripts usam como alerta?

**Respostas:** 1) A previsão saiu do intervalo $[0,1]$ — probabilidade
não pode passar de 1. 2) **Não** — essa é uma libertação do modelo. 3)
**10** eventos por parâmetro.

---

## ✅ Para levar

- Resposta binária + regressão linear = três problemas (intervalo,
  variância e resíduos).
- A logística modela $P(Y=1 \mid \mathbf{x})$ com a **sigmoide**, que
  vive entre 0 e 1.
- **Análise** responde "qual o efeito e quão confiável" — predição
  responde "qual a classe". Este tutorial é sobre análise.

---
**Próximo:** [2. O Modelo Logístico — a porta que abre devagar](./02_modelo_logistico.md)
