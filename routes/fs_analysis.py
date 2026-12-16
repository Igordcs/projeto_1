"""Projeto 3 — rotas das páginas de resultados (/projeto3/selecao, /hibrido, /qualidade, ...).

STUB criado pela P1 na Etapa 0 (só para o app subir e o menu lateral funcionar).
A P4 substitui este arquivo inteiro pela implementação real (contrato, seção 4.8).
"""

from __future__ import annotations

from flask import Blueprint, render_template

fs_bp = Blueprint("fs", __name__, url_prefix="/projeto3")


@fs_bp.route("/selecao")
def selecao():
    return render_template("projeto3/selecao.html", active_page="fs_selecao")


@fs_bp.route("/hibrido")
def hibrido():
    return render_template("projeto3/hibrido.html", active_page="fs_hibrido")


@fs_bp.route("/qualidade")
def qualidade():
    return render_template("projeto3/qualidade.html", active_page="fs_qualidade")


@fs_bp.route("/comparacao-times")
def comparacao_times():
    return render_template("projeto3/comparacao_times.html", active_page="fs_comparacao")


@fs_bp.route("/relatorio")
def relatorio():
    return render_template("projeto3/relatorio.html", active_page="fs_relatorio")
