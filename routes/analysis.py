"""Stub temporário da Etapa 0 (dono: Pessoa 4)."""

from __future__ import annotations

from flask import Blueprint, render_template

analysis_bp = Blueprint("analysis", __name__)


@analysis_bp.route("/parte1")
def parte1():
    return render_template("parte1.html", active_page="clustering_parte1")


@analysis_bp.route("/parte2")
def parte2():
    return render_template("parte2.html", active_page="clustering_parte2")


@analysis_bp.route("/comparacao")
def comparacao():
    return render_template("comparacao.html", active_page="clustering_comparacao")


@analysis_bp.route("/parte3")
def parte3():
    return render_template("parte3.html", active_page="clustering_parte3")
