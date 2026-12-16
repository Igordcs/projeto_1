"""Projeto 3 — registro das técnicas de seleção de variáveis.

Cada técnica é um módulo independente (`selection/<chave>.py`) com a interface da seção 4.4 do
contrato. Este pacote só sabe localizar e executar os módulos; não depende da implementação deles.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from types import ModuleType

from core.fs_preprocess import diagnose
from selection.base import MethodResult

METHOD_KEYS: list[str] = [
    "pearson", "spearman", "pvalue", "vif", "mutual_info", "random_forest", "permutation", "lasso",
]
METHOD_FAMILIES: dict[str, str] = {
    "pearson": "Baseado em correlação",
    "spearman": "Baseado em correlação",
    "pvalue": "Estatístico",
    "vif": "Estatístico",
    "mutual_info": "Estatístico (teoria da informação)",
    "random_forest": "Machine Learning",
    "permutation": "Machine Learning",
    "lasso": "Seleção estatística de modelos (regularização)",
}
DEFAULT_HYBRID: list[str] = ["pearson", "random_forest", "permutation", "lasso"]  # exemplo do PDF


def get_module(key: str) -> ModuleType:
    """Importa e devolve `selection.<key>`. ValueError se a chave não for uma técnica registrada."""
    if key not in METHOD_KEYS:
        raise ValueError(f"Técnica inválida: {key!r}. Opções: {METHOD_KEYS}.")
    return importlib.import_module(f"selection.{key}")


@lru_cache(maxsize=512)
def _run_method_cached(key: str, team: str, target: str, mode: str, window: int, treat: bool) -> MethodResult:
    diag = diagnose(team, target, mode, window, treat)
    return get_module(key).rank(diag.X, diag.y)


def run_method(
    key: str, team: str, target: str, mode: str = "mesmo_jogo", window: int = 5, treat: bool = True
) -> MethodResult:
    """Roda uma técnica sobre `diagnose(...).X` e `.y`. Cacheado por parâmetros.
    Propaga NotImplementedError enquanto o módulo da técnica for stub."""
    return _run_method_cached(key, team, target, mode, int(window), bool(treat))


def run_all(
    team: str, target: str, mode: str = "mesmo_jogo", window: int = 5, treat: bool = True
) -> dict[str, MethodResult]:
    """{chave: MethodResult} para as 8 técnicas, na ordem de METHOD_KEYS."""
    return {key: run_method(key, team, target, mode, window, treat) for key in METHOD_KEYS}
