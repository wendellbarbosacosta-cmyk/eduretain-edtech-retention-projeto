"""Suíte de testes unitários e validação analítica EduRetain Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline_edtech_retention_analytics import (
    DEFAULT_DATASET_PATH,
    EduRetainConfig,
    answer_business_questions,
    build_edtech_dataset,
    classify_dropout_tier,
    classify_dropout_tiers,
    classify_lms_tier,
    classify_lms_tiers,
    classify_unit_economics_tier,
    classify_unit_economics_tiers,
    compute_executive_kpis,
    generate_visual_deliverables,
    load_or_generate_dataset,
    responder_efeito_tutoria,
    responder_pergunta_1,
    responder_pergunta_2,
    simulate_full_retention_plan,
)


def test_config_defaults_and_immutability() -> None:
    """Garante imutabilidade e valores padrão do Plano de Blindagem."""
    cfg = EduRetainConfig()
    assert cfg.cost_tutoria_per_cohort_rs == 24_000.0
    assert cfg.cost_regua_pix_per_cohort_rs == 11_500.0
    assert cfg.cost_nivelamento_per_cohort_rs == 14_500.0
    with pytest.raises(AttributeError):
        cfg.tutoria_capture_ead = 0.90  # type: ignore[misc]


def test_scalar_and_vectorized_tier_classifiers() -> None:
    """Verifica paridade total entre classificadores escalares e vetorizados."""
    dropouts = [8.5, 14.0, 22.0, 22.1, 35.0]
    lms_scores = [40.0, 54.9, 55.0, 74.9, 75.0, 92.0]
    ltv_cacs = [1.2, 1.99, 2.0, 2.99, 3.0, 6.5]

    assert [classify_dropout_tier(v) for v in dropouts] == list(
        classify_dropout_tiers(np.array(dropouts))
    )
    assert [classify_lms_tier(v) for v in lms_scores] == list(
        classify_lms_tiers(np.array(lms_scores))
    )
    assert [classify_unit_economics_tier(v) for v in ltv_cacs] == list(
        classify_unit_economics_tiers(np.array(ltv_cacs))
    )


def test_build_vectorized_dataset_integrity() -> None:
    """Valida schema idêntico ao CSV calibrado, determinismo e zero nulos."""
    df_a = build_edtech_dataset(n_cohorts=120, seed=42)
    df_b = build_edtech_dataset(n_cohorts=120, seed=42)

    assert df_a.shape == (120, 24)
    assert df_a.isna().sum().sum() == 0
    pd.testing.assert_frame_equal(df_a, df_b)
    assert "id_turma" in df_a.columns
    assert "taxa_aprovacao_disciplinas_pct" in df_a.columns
    assert set(df_a["possui_tutoria_ativa"].unique()).issubset({0, 1})


def test_calibrated_csv_identities_and_totals() -> None:
    """Valida identidades contábeis e financeiras no CSV calibrado."""
    assert DEFAULT_DATASET_PATH.exists()
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)

    assert df.shape == (500, 24)
    assert df.isna().sum().sum() == 0

    rec_diff = (
        df["receita_anual_liquida_rs"]
        - df["alunos_matriculados"] * df["ticket_liquido_rs"] * 12
    ).abs().max()
    dreno_diff = (
        df["dreno_receita_total_rs"]
        - (df["perda_evasao_anual_rs"] + df["perda_inadimplencia_anual_rs"])
    ).abs().max()
    ltv_cac_diff = (
        df["ltv_cac_ratio"]
        - (df["ltv_por_aluno_rs"] / df["cac_por_aluno_rs"]).round(2)
    ).abs().max()

    assert rec_diff == 0
    assert dreno_diff == 0
    assert ltv_cac_diff == 0.0


def test_compute_executive_kpis_weighted_and_int_bool_safety() -> None:
    """Valida KPIs ponderados por alunos e segurança booleana de tutoria."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    kpis = compute_executive_kpis(df)

    assert kpis.total_turmas == 500
    assert kpis.total_alunos == 70_954
    assert round(kpis.receita_anual_liquida_rs / 1e6, 2) == 555.98
    assert round(kpis.taxa_evasao_media_pct, 1) == 24.1
    assert kpis.turmas_evasao_critica == 250
    assert round(kpis.engajamento_lms_medio, 1) == 63.3
    assert kpis.turmas_lms_critico == 117
    assert round(kpis.taxa_inadimplencia_media_pct, 1) == 10.7
    assert round(kpis.cobertura_tutoria_pct, 1) == 31.1
    assert round(kpis.ltv_cac_medio, 2) == 5.05
    assert round(kpis.dreno_receita_total_rs / 1e6, 2) == 112.55


def test_simulate_full_retention_plan_vectorized_metrics() -> None:
    """Valida retorno financeiro, ROI, payback e evasão projetada."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    plan = simulate_full_retention_plan(df)

    assert int(plan["turmas_impactadas"]) == 426
    assert round(plan["economia_tutoria_rs"] / 1e6, 2) == 17.06
    assert round(plan["economia_inadimplencia_rs"] / 1e6, 2) == 14.10
    assert round(plan["economia_nivelamento_rs"] / 1e6, 2) == 9.66
    assert round(plan["economia_total_rs"] / 1e6, 2) == 40.82
    assert round(plan["investimento_ano1_rs"] / 1e6, 2) == 16.66
    assert round(plan["ganho_liquido_ano1_rs"] / 1e6, 2) == 24.16
    assert round(plan["payback_meses"], 1) == 4.9
    assert round(plan["roi_ano1_multiplo"], 2) == 2.45
    assert round(plan["evasao_projetada_pct"], 1) == 15.7
    assert round(plan["ltv_cac_projetado"], 2) == 6.02


def test_question_1_modalities_and_tutoria_effect() -> None:
    """Confirma liderança de risco no EAD e efeito causal da Tutoria Ativa."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    q1 = responder_pergunta_1(df)
    tut = responder_efeito_tutoria(df)

    ead_row = q1.loc[q1["modalidade"] == "EAD 100% Digital"].iloc[0]
    assert ead_row["evasao_media_pct"] == 31.5
    assert ead_row["ltv_cac_medio"] == 2.80

    sem_tut = tut.loc[~tut["possui_tutoria_bool"]].iloc[0]
    com_tut = tut.loc[tut["possui_tutoria_bool"]].iloc[0]
    assert int(com_tut["turmas"]) == 173
    assert int(sem_tut["turmas"]) == 327
    assert com_tut["evasao_media_pct"] == 11.9
    assert sem_tut["evasao_media_pct"] == 29.6


def test_question_2_lms_predictive_power() -> None:
    """Confirma disparidade preditiva de evasão entre tiers do LMS."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    q2 = responder_pergunta_2(df)

    crit = q2.loc[
        q2["tier_engajamento_lms"] == "Engajamento Crítico (< 55)"
    ].iloc[0]
    alto = q2.loc[
        q2["tier_engajamento_lms"] == "Alto Engajamento (>= 75)"
    ].iloc[0]

    assert int(crit["turmas"]) == 117
    assert int(alto["turmas"]) == 141
    assert crit["evasao_media_pct"] > 35.0
    assert alto["evasao_media_pct"] < 10.0


def test_answer_business_questions_structure() -> None:
    """Valida retorno consolidado das respostas às 3 perguntas executivas."""
    df = build_edtech_dataset(n_cohorts=80, seed=7)
    answers = answer_business_questions(df)

    assert set(answers.keys()) == {
        "pergunta_1_modalidades",
        "pergunta_1_efeito_tutoria",
        "pergunta_2_poder_preditivo_lms",
        "pergunta_3_plano_blindagem",
    }
    assert isinstance(answers["pergunta_1_modalidades"], pd.DataFrame)
    assert isinstance(answers["pergunta_1_efeito_tutoria"], pd.DataFrame)
    assert isinstance(answers["pergunta_2_poder_preditivo_lms"], pd.DataFrame)
    assert isinstance(answers["pergunta_3_plano_blindagem"], dict)


def test_generate_visual_deliverables_creates_artifacts(tmp_path: Path) -> None:
    """Verifica geração dos 2 PNGs (300 DPI) e do dashboard Plotly HTML."""
    df = load_or_generate_dataset(DEFAULT_DATASET_PATH)
    artifacts = generate_visual_deliverables(df, output_dir=tmp_path)

    for key in (
        "evasao_modalidade_chart",
        "lms_correlacao_chart",
        "matriz_ltv_cac_html",
    ):
        artifact_path = artifacts[key]
        assert artifact_path.exists()
        assert artifact_path.stat().st_size > 10_000
