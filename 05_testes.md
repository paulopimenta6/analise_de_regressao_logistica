# 5. Testes de Hipóteses — o Tribunal das Hipóteses ⚖️

> **Continuando o caso:** o Seu Bento tem o modelo ajustado. Agora vem a
> audiência. Há evidências de associação entre as preditoras e o
> recebimento do vale-café? O **TRV** avalia o bloco e o **Wald** permite
> examinar cada coeficiente ou um conjunto de restrições.

🎯 **Neste capítulo:**

- **Teste da Razão de Verossimilhanças (TRV)** — o julgamento global;
- **Teste de Wald** — o interrogatório de cada coeficiente;
- TRV vs. Wald: quando usar cada um;
- **Wald múltiplo** — julgar restrições em conjunto;
- **intervalos de confiança** — a sentença com margem de erro.

Os testes quantificam a evidência contra uma hipótese nula sob as
suposições do modelo. A interpretação causal exige um desenho de estudo
e hipóteses que a sustentem.

---

## 5.1 Teste da Razão de Verossimilhanças (TRV) — Global

### Objetivo

Avaliar se o modelo completo é **globalmente** superior ao modelo nulo
(modelo sem preditoras — "todos iguais perante o sorteio").

### Hipóteses

$$H_0: \beta_1 = \beta_2 = \cdots = \beta_p = 0$$
$$H_1: \exists\, j \in \{1,\ldots,p\} \text{ tal que } \beta_j \neq 0$$

### Estatística de Teste

$$G = 2\left[\ell(\hat{\boldsymbol{\beta}}) - \ell_0\right]$$

Sob $H_0$, para amostras grandes:

$$G \stackrel{H_0}{\sim} \chi^2_{(p)}$$

onde $p$ é o número de preditoras (a diferença no número de parâmetros
entre os dois modelos).

### Interpretação

$G$ mede o **ganho de ajuste** ao adicionar as $p$ preditoras. Quanto
maior $G$, maior a evidência contra $H_0$ — o bloco de variáveis
"convence o júri".

### Protocolo de Decisão

1. Fixar $\alpha$ (geralmente $0{,}05$);
2. Calcular $G = 2[\ell(\hat{\boldsymbol{\beta}}) - \ell_0]$;
3. Obter valor-p: $P(\chi^2_{(p)} \geq G)$;
4. Se valor-p $< \alpha$, rejeitar $H_0$ — o modelo é globalmente
   significativo.

### Relação com Deviance

$G$ equivale à **redução de deviance**: $G = D_0 - D$, onde $D_0$ é a
deviance nula e $D$ a deviance residual. (Já vimos no Capítulo 4 — é a
mesma música, dois instrumentos.)

---

## 5.2 Teste de Wald — Coeficientes Individuais

### Objetivo

Avaliar a significância de **cada coeficiente** individualmente,
mantendo as demais variáveis no modelo.

### Hipóteses

Para cada $j = 0, 1, \ldots, p$:

$$H_0: \beta_j = 0 \qquad \text{vs.} \qquad H_1: \beta_j \neq 0$$

### Estatística de Teste

As distribuições de referência abaixo são aproximações para grandes amostras.

**Forma Qui-Quadrado:**

$$W_j = \left(\frac{\hat{\beta}_j}{\widehat{SE}(\hat{\beta}_j)}\right)^2
\stackrel{H_0}{\sim} \chi^2_{(1)}$$

**Forma Normal (z):**

$$z_j = \frac{\hat{\beta}_j}{\widehat{SE}(\hat{\beta}_j)}
\stackrel{H_0}{\sim} \mathcal{N}(0,1)$$

As duas formas são equivalentes: $W_j = z_j^2$.

### Erro Padrão

O erro padrão de $\hat{\beta}_j$ é a raiz quadrada do $j$-ésimo
elemento diagonal da matriz de covariância:

$$\widehat{\text{Cov}}(\hat{\boldsymbol{\beta}}) =
\left(\mathbf{X}^\top \widehat{\mathbf{W}} \mathbf{X}\right)^{-1}$$

onde $\widehat{\mathbf{W}} = \text{diag}\{\hat{\pi}_i(1 - \hat{\pi}_i)\}$.

### Tabela de Decisão

| Valor-p | Interpretação |
|:---:|:---|
| $< 0{,}001$ | Evidência muito forte contra $H_0$ (`***`) |
| $< 0{,}01$ | Evidência forte contra $H_0$ (`**`) |
| $< 0{,}05$ | Evidência moderada contra $H_0$ (`*`) |
| $\geq 0{,}05$ | Insuficiente para rejeitar $H_0$ |

> ⚠️ **Cilada:** valor-p "muito pequeno" não mede a **magnitude** do
> efeito. Um efeito minúsculo com amostra enorme também dá $p < 0{,}001$.
> Reporte sempre o IC do OR junto.

---

## 5.3 TRV vs. Wald: Comparação

| Aspecto | TRV | Wald |
|:---|:---|:---|
| Escopo | Global ou subconjunto de parâmetros | Individual ou conjunto de restrições |
| Invariância a reparametrização | Sim | Não |
| Precisão | A aproximação pode falhar em amostras pequenas | Pode ser instável para $\lvert\hat{\beta}_j\rvert \to \infty$ (efeito Hauck-Donner) |
| Cálculo | Requer ajustar dois modelos | Apenas o modelo completo |
| Saída do R | `anova(modelo_nulo, modelo, test="Chisq")` | `summary(modelo)` (z value) |
| Saída Python | `2 * (modelo_sm.llf - modelo_sm.llnull)` | `modelo_sm.tvalues`² |

> 💡 **Recomendação:** prefira **TRV** para decisões globais (testar um
> conjunto de variáveis) e **Wald** como aproximação rápida para
> coeficientes individuais. A equivalência assintótica vale quando os
> testes avaliam a mesma hipótese sob condições regulares.

---

## 5.4 Teste de Wald para Múltiplos Coeficientes

Para testar simultaneamente $q$ restrições lineares
$\mathbf{R}\boldsymbol{\beta} = \mathbf{0}$:

$$W = (\mathbf{R}\hat{\boldsymbol{\beta}})^\top
\left(\mathbf{R}\,\widehat{\text{Cov}}(\hat{\boldsymbol{\beta}})\,\mathbf{R}^\top\right)^{-1}
(\mathbf{R}\hat{\boldsymbol{\beta}})
\stackrel{H_0}{\sim} \chi^2_{(q)}$$

**Exemplo:** testar se $\beta_1 = \beta_2 = 0$ (duas preditoras):

$$\mathbf{R} = \begin{pmatrix}
0 & 1 & 0 \\
0 & 0 & 1
\end{pmatrix}$$

---

## 5.5 Intervalos de Confiança 🎯

Os intervalos abaixo usam nível de confiança de **95%** ($\alpha = 0{,}05$);
em repetições do estudo sob as mesmas condições, aproximadamente 95%
dos intervalos assim construídos cobririam o parâmetro verdadeiro.
Usamos o quantil normal $z_{0{,}975} \approx 1{,}96$.

### Para Coeficientes $\beta_j$

$$\mathrm{IC}_{0{,}95}(\beta_j) = \hat{\beta}_j \pm z_{0{,}975} \cdot \widehat{SE}(\hat{\beta}_j)$$

### Para Odds Ratios $e^{\beta_j}$

$$\mathrm{IC}_{0{,}95}(OR_j) = \exp\left(\hat{\beta}_j \pm z_{0{,}975} \cdot \widehat{SE}(\hat{\beta}_j)\right)$$

**Interpretação:** se o IC do OR **excluir 1**, o efeito é
estatisticamente significativo ao nível $\alpha$. O intervalo de Wald mostra a magnitude e a precisão da estimativa.

---

## 🧪 Teste seu radar (respostas no fim)

1. $W_j = 4$ e $z_j = 2$: são consistentes? (Lembre: $W = z^2$.)
2. Qual teste exige ajustar **dois** modelos?
3. Um IC do OR de $[0{,}98; 1{,}05]$: significativo ou não?

**Respostas:** 1) Sim — $2^2 = 4$. 2) O **TRV** (modelo completo vs.
nulo). 3) **Não** — o IC contém 1.

---

## ✅ Para levar

- **TRV** compara modelos aninhados ajustados aos mesmos dados.
- **Wald** interroga cada coeficiente, usando apenas o modelo completo.
- **IC do OR** é a síntese: significância + incerteza + magnitude.
- Valor-p pequeno ≠ efeito grande. Sempre olhe o OR e seu IC.

---
**Anterior:** [4. Avaliação](./04_avaliacao.md) |
**Próximo:** [6. Da Teoria ao Código](./06_da_teoria_ao_codigo.md)
