# Executado pelo teste Python em diretório temporário com dados simulados.
raiz <- commandArgs(trailingOnly = TRUE)[1]
source(file.path(raiz, "07_implementacao_r.R"))

dados <- carregar_dados()$dados
modelo <- ajustar_modelo(dados)
trv <- teste_trv(modelo)
hl <- teste_hosmer_lemeshow(modelo)
nova <- predicao_nova_obs(modelo)
valores <- c(coef(modelo), trv$G, trv$pval, hl$C_hat, hl$pval, nova$prob)
writeLines(sprintf("%.15g", valores), "resultados_r.txt")

partes <- dividir_dados(dados)
stopifnot(nrow(partes$tr) == 245, nrow(partes$te) == 105,
          sum(partes$tr$y) == 71, sum(partes$te$y) == 31)
tab <- tabela_coeficientes(modelo)
stopifnot(isTRUE(all.equal(tab$IC_2.5_OR[-1],
                           unname(exp(confint.default(modelo)[-1, 1])))))
# Uma ordenação invertida deve produzir AUC zero, sem ajuste automático.
stopifnot(plotar_roc(partes$te, 1 - partes$te$y) == 0)

CAMINHO_CSV <- tempfile(fileext = ".csv")
casos <- data.frame(y = c(0, 1, 0, 1, NA), x1 = 1:5, x2 = 5:1)
write_csv(casos, CAMINHO_CSV)
stopifnot(carregar_dados()$N == 4)
casos$y[1] <- 0.5
write_csv(casos, CAMINHO_CSV)
erro <- tryCatch(carregar_dados(), error = conditionMessage)
stopifnot(grepl("0 e 1", erro))

VARIAVEIS_PRED <- "x1"
analise_exploratoria(dados)
empates <- data.frame(y = c(0, 0, 0, 1, 1, 1, 1, 0), x1 = rep(0:1, each = 4))
stopifnot(is.null(teste_hosmer_lemeshow(ajustar_modelo(empates))))
