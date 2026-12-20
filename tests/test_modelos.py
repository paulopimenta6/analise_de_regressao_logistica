"""Valida o exemplo, as entradas e os resultados das duas implementações."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("logistica", RAIZ / "08_implementacao_python.py")
logistica = importlib.util.module_from_spec(spec)
spec.loader.exec_module(logistica)


class TestModelos(unittest.TestCase):
    def setUp(self):
        pasta = tempfile.TemporaryDirectory()
        self.addCleanup(pasta.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(pasta.name)
        self.saida = io.StringIO()
        captura = contextlib.redirect_stdout(self.saida)
        captura.__enter__()
        self.addCleanup(captura.__exit__, None, None, None)

    def test_exemplo_capitulo_6(self):
        logistica.main()
        for trecho in ("Classe 1: 102", "Treino: 245", "Teste: 105",
                       "AME(x1) = 0.0118", "MEM(x1) = 0.0133",
                       "5.1847", "AUC = 0.6979", "Probabilidade: 0.3790"):
            self.assertIn(trecho, self.saida.getvalue())
        for grafico in ("python_eda.png", "python_roc.png"):
            self.assertGreater(Path(grafico).stat().st_size, 0)

    def test_validacao_csv(self):
        dados = pd.DataFrame({"y": [0, 1, 0, 1, np.nan], "x1": range(5), "x2": range(5)})
        dados.to_csv("dados.csv", index=False)
        self.assertEqual(logistica.carregar_dados()[1:], (2, 2, 4))
        for coluna, valor, aviso in (("y", 0.5, "0 e 1"), ("y", 1, "cada classe"),
                                     ("x1", np.inf, "finitos")):
            with self.subTest(coluna=coluna, valor=valor):
                invalido = dados.astype(float)
                invalido.loc[0, coluna] = valor
                invalido.to_csv("dados.csv", index=False)
                with self.assertRaisesRegex(ValueError, aviso):
                    logistica.carregar_dados()

    def test_uma_preditora_e_empates(self):
        with patch.object(logistica, "VARIAVEIS_PRED", ["x1"]):
            logistica.main()
            x = np.repeat([0., 1.], 4).reshape(-1, 1)
            y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
            modelo = logistica.ajustar_modelo(x, y)
            self.assertIsNone(logistica.teste_hosmer_lemeshow(modelo, y))
            with self.assertRaisesRegex(ValueError, "colineares"):
                logistica.ajustar_modelo(np.ones_like(x), y)

    def test_concordancia_com_r(self):
        # O R usa o mesmo CSV completo para excluir diferenças de amostragem.
        logistica.criar_dados_simulados()
        dados, *_ = logistica.carregar_dados()
        X = dados[["x1", "x2"]].to_numpy()
        y = dados["y"].to_numpy()
        modelo = logistica.ajustar_modelo(X, y)
        prob, _ = logistica.avaliar_modelo(modelo, X, y)
        np.testing.assert_allclose(prob, modelo.predict())
        comparacao = [*modelo.params, *logistica.teste_trv(modelo),
                      *logistica.teste_hosmer_lemeshow(modelo, y),
                      logistica.predicao_nova_obs(modelo)]
        subprocess.run(["Rscript", "--vanilla", RAIZ / "tests/test_modelo.R", RAIZ],
                       check=True, stdout=subprocess.DEVNULL)
        np.testing.assert_allclose(np.loadtxt("resultados_r.txt"), comparacao,
                                   atol=1e-8, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
