# Regressão logística binária em R e Python

Qual é a relação entre a idade de um cliente, seu consumo e a chance de
ganhar um vale-café? Este tutorial usa 350 clientes simulados para
explicar como estimar um modelo logístico, interpretar razões de chances
e avaliar a incerteza das estimativas.

**[Mapa do tutorial](./00_README.md)** · [Introdução](./01_introducao.md) ·
[Leitura dos resultados](./06_da_teoria_ao_codigo.md) · [Glossário](./09_glossario.md)

## Execute o exemplo

Abra um terminal na raiz do projeto. Escolha R ou Python. Para reproduzir
os números do capítulo 6, execute Python primeiro em uma pasta sem
`dados.csv`. O segundo script reutiliza o CSV, mas pode selecionar outras
linhas para treino.

### Python

Em Linux ou macOS, crie um ambiente virtual e execute o script.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python 08_implementacao_python.py
```

### R

```bash
Rscript 07_implementacao_r.R
```

O script tenta instalar os pacotes ausentes pelo CRAN na primeira execução.
No RStudio, abra o projeto, carregue o script com `source("07_implementacao_r.R")`
e chame `main()`.

## Confira a análise

Os scripts imprimem coeficientes, intervalos de confiança, efeitos
marginais, testes e diagnósticos. Os gráficos de exploração e da curva
ROC ficam na pasta de execução em `*_eda.png` e `*_roc.png`.

Para usar dados próprios, forneça um CSV com cabeçalho, vírgula como
separador e ponto decimal. A resposta deve ser 0 ou 1. Configure a
resposta, as preditoras numéricas e a nova observação no início de cada
script. Mantenha seus dados fora dos commits.

## Execute os testes

Com R e o ambiente Python disponíveis, rode o comando abaixo na raiz.
Os testes usam uma pasta temporária e comparam os dois modelos nas
mesmas observações.

```bash
python -m unittest discover -s tests -v
```

## Autoria

Paulo Pimenta · [Notas manuscritas originais](./analise_de_regressao_logistica_versao_1.pdf)
· [Licença MIT](./LICENSE)
