"""EduRetain Analytics — Pipeline Executivo de Retenção Acadêmica & LTV/CAC.

Segmento: EdTech & Ensino Superior Privado (EAD, Híbrido, Presencial e MBA)
Problema de Negócio:
    Diagnosticar a erosão de receita recorrente causada por evasão precoce
    (dropout semestral), baixo engajamento no LMS e inadimplência de
    mensalidades, quantificando o efeito causal da Tutoria Ativa e o ROI de
    um plano integrado de retenção em 12 meses.

Padrão de Engenharia: Python 3.11+, PEP 8, Type Hints, NumPy/Pandas vetorizado,
Seaborn (300 DPI) e Plotly.
Autor: Wendell Barbosa Costa
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
elif isinstance(getattr(sys.stdout, "buffer", None), io.BufferedWriter):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )

# =============================================================================
# 1. CONSTANTES DE NEGÓCIO E CONFIGURAÇÃO (PADRÃO MERCADO EDTECH / INEP)
# =============================================================================

SEED: int = 42
TOTAL_COHORTS: int = 500
OUTPUT_DIR: Path = Path("relatorios_edtech_retencao")
DEFAULT_DATASET_PATH: Path = Path("dataset_edtech_retencao_turmas.csv")

# Limiares executivos de classificação (Regras de Negócio)
DROPOUT_CRITICAL_THRESHOLD: float = 22.0
DROPOUT_ATTENTION_THRESHOLD: float = 14.0
LMS_CRITICAL_THRESHOLD: float = 55.0
LMS_HIGH_THRESHOLD: float = 75.0
LTV_CAC_HEALTHY_THRESHOLD: float = 3.0
LTV_CAC_PRESSURE_THRESHOLD: float = 2.0

# Premissas financeiras do Simulador Ano 1 (CAPEX + OPEX por turma elegível)
COST_TUTORIA_PER_COHORT_RS: float = 24_000.0
COST_REGUA_PIX_PER_COHORT_RS: float = 11_500.0
COST_NIVELAMENTO_PER_COHORT_RS: float = 14_500.0

MODALITY_SPECS: Dict[str, Dict[str, object]] = {
    "EAD 100% Digital": {
        "weight": 0.38,
        "students": (110, 290),
        "gross_tuition": (340, 560),
        "discount": (22.0, 46.0),
        "dropout": 26.8,
        "lms": 56.0,
        "delinquency": 10.6,
        "cac": (1150, 1750),
        "semesters": 6.2,
        "tutoria_prob": 0.28,
    },
    "Híbrido / Semipresencial": {
        "weight": 0.24,
        "students": (75, 195),
        "gross_tuition": (620, 980),
        "discount": (18.0, 38.0),
        "dropout": 18.6,
        "lms": 66.0,
        "delinquency": 9.2,
        "cac": (1650, 2450),
        "semesters": 6.8,
        "tutoria_prob": 0.36,
    },
    "Presencial Graduação": {
        "weight": 0.23,
        "students": (55, 150),
        "gross_tuition": (1150, 1950),
        "discount": (14.0, 34.0),
        "dropout": 15.2,
        "lms": 71.0,
        "delinquency": 11.4,
        "cac": (2400, 3550),
        "semesters": 7.4,
        "tutoria_prob": 0.42,
    },
    "Pós-Graduação & MBA Executivo": {
        "weight": 0.15,
        "students": (40, 115),
        "gross_tuition": (1350, 2400),
        "discount": (10.0, 26.0),
        "dropout": 12.8,
        "lms": 75.0,
        "delinquency": 6.4,
        "cac": (2600, 3900),
        "semesters": 3.6,
        "tutoria_prob": 0.54,
    },
}

REGION_SPECS: Dict[str, Tuple[float, float, float, float]] = {
    # (weight, dropout_offset, delinquency_offset, lms_offset)
    "São Paulo Capital & Metropolitano (SP)": (0.29, 1.4, 0.8, -1.0),
    "Nordeste Polos Digitais (BA/PE/CE)": (0.23, 3.6, 2.5, -4.5),
    "Rio de Janeiro & Espírito Santo (RJ/ES)": (0.18, 2.4, 1.8, -2.5),
    "Minas Gerais & Centro-Oeste (MG/DF/GO)": (0.16, -1.4, -0.9, 2.5),
    "Sul — Paraná & Rio Grande do Sul (PR/RS)": (0.14, -3.2, -2.2, 5.0),
}

AREA_SPECS: Dict[str, Tuple[float, float, float]] = {
    # (weight, dropout_offset, tuition_multiplier)
    "Tecnologia, Dados & Engenharia": (0.27, 2.1, 1.12),
    "Gestão, Negócios & Direito": (0.34, -0.4, 1.00),
    "Saúde & Biológicas": (0.22, -2.6, 1.24),
    "Licenciaturas & Humanidades": (0.17, 3.4, 0.84),
}


@dataclass(frozen=True)
class EduRetainConfig:
    """Parâmetros imutáveis de custo, elegibilidade e captura em 12 meses."""

    cost_tutoria_per_cohort_rs: float = COST_TUTORIA_PER_COHORT_RS
    cost_regua_pix_per_cohort_rs: float = COST_REGUA_PIX_PER_COHORT_RS
    cost_nivelamento_per_cohort_rs: float = COST_NIVELAMENTO_PER_COHORT_RS
    tutoria_dropout_trigger_pct: float = 14.0
    tutoria_lms_trigger_score: float = 65.0
    tutoria_capture_ead: float = 0.34
    tutoria_capture_default: float = 0.27
    tutoria_ltv_multiplier: float = 0.62
    tutoria_dropout_floor_pct: float = 5.5
    delinquency_trigger_pct: float = 8.0
    delinquency_high_pct: float = 12.0
    delinquency_capture_high: float = 0.44
    delinquency_capture_base: float = 0.34
    delinquency_ltv_uplift: float = 0.08
    nivelamento_lms_trigger_score: float = 70.0
    nivelamento_approval_trigger_pct: float = 80.0
    nivelamento_lms_critical_score: float = 55.0
    nivelamento_capture_critical: float = 0.22
    nivelamento_capture_base: float = 0.14
    nivelamento_dropout_reduction_factor: float = 0.72
    nivelamento_ltv_multiplier: float = 0.45
    nivelamento_dropout_floor_pct: float = 5.0


@dataclass(frozen=True)
class ExecutiveKPIs:
    """Estrutura consolidada de KPIs executivos do portfólio acadêmico."""

    total_turmas: int
    total_alunos: int
    receita_anual_liquida_rs: float
    ticket_liquido_medio_rs: float
    taxa_evasao_media_pct: float
    turmas_evasao_critica: int
    engajamento_lms_medio: float
    turmas_lms_critico: int
    taxa_inadimplencia_media_pct: float
    cobertura_tutoria_pct: float
    ltv_cac_medio: float
    nps_academico_medio: float
    perda_evasao_total_rs: float
    perda_inadimplencia_total_rs: float
    dreno_receita_total_rs: float


# =============================================================================
# 2. REGRAS DE NEGÓCIO & CLASSIFICAÇÃO (ESCALAR + VETORIZADA)
# =============================================================================


def classify_dropout_tier(evasao_pct: float) -> str:
    """Classifica o risco semestral de evasão conforme régua EdTech/INEP."""
    if evasao_pct > DROPOUT_CRITICAL_THRESHOLD:
        return "Evasão Crítica (> 22%)"
    if evasao_pct >= DROPOUT_ATTENTION_THRESHOLD:
        return "Atenção (14% - 22%)"
    return "Retenção Saudável (< 14%)"


def classify_dropout_tiers(evasao_pct: pd.Series | np.ndarray) -> np.ndarray:
    """Classificação vetorizada de faixas semestrais de evasão."""
    values = np.asarray(evasao_pct, dtype=float)
    return np.select(
        [
            values > DROPOUT_CRITICAL_THRESHOLD,
            values >= DROPOUT_ATTENTION_THRESHOLD,
        ],
        ["Evasão Crítica (> 22%)", "Atenção (14% - 22%)"],
        default="Retenção Saudável (< 14%)",
    )


def classify_lms_tier(score: float) -> str:
    """Segmenta o índice de engajamento digital no LMS (0 a 100)."""
    if score < LMS_CRITICAL_THRESHOLD:
        return "Engajamento Crítico (< 55)"
    if score < LMS_HIGH_THRESHOLD:
        return "Engajamento Moderado (55 - 74)"
    return "Alto Engajamento (>= 75)"


def classify_lms_tiers(scores: pd.Series | np.ndarray) -> np.ndarray:
    """Classificação vetorizada do engajamento digital no LMS."""
    values = np.asarray(scores, dtype=float)
    return np.select(
        [values < LMS_CRITICAL_THRESHOLD, values < LMS_HIGH_THRESHOLD],
        ["Engajamento Crítico (< 55)", "Engajamento Moderado (55 - 74)"],
        default="Alto Engajamento (>= 75)",
    )


def classify_unit_economics_tier(ltv_cac: float) -> str:
    """Avalia a sustentabilidade de Unit Economics (LTV / CAC)."""
    if ltv_cac < LTV_CAC_PRESSURE_THRESHOLD:
        return "Destruição de Valor (< 2,0x)"
    if ltv_cac < LTV_CAC_HEALTHY_THRESHOLD:
        return "Pressão de Margem (2,0x - 2,99x)"
    return "Unit Economics Saudável (>= 3,0x)"


def classify_unit_economics_tiers(
    ltv_cac_ratios: pd.Series | np.ndarray,
) -> np.ndarray:
    """Classificação vetorizada de sustentabilidade LTV / CAC."""
    values = np.asarray(ltv_cac_ratios, dtype=float)
    return np.select(
        [
            values < LTV_CAC_PRESSURE_THRESHOLD,
            values < LTV_CAC_HEALTHY_THRESHOLD,
        ],
        ["Destruição de Valor (< 2,0x)", "Pressão de Margem (2,0x - 2,99x)"],
        default="Unit Economics Saudável (>= 3,0x)",
    )


# =============================================================================
# 3. INGESTÃO E MODELAGEM VETORIZADA DA BASE DE TURMAS
# =============================================================================


def build_edtech_dataset(
    n_cohorts: int = TOTAL_COHORTS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Gera base determinística vetorizada de turmas com regras de retenção."""
    rng = np.random.default_rng(seed)

    mod_names = np.array(list(MODALITY_SPECS.keys()))
    mod_weights = np.array(
        [float(MODALITY_SPECS[m]["weight"]) for m in mod_names]
    )
    mod_s_low = np.array(
        [float(MODALITY_SPECS[m]["students"][0]) for m in mod_names]  # type: ignore[index]
    )
    mod_s_high = np.array(
        [float(MODALITY_SPECS[m]["students"][1]) for m in mod_names]  # type: ignore[index]
    )
    mod_t_low = np.array(
        [float(MODALITY_SPECS[m]["gross_tuition"][0]) for m in mod_names]  # type: ignore[index]
    )
    mod_t_high = np.array(
        [float(MODALITY_SPECS[m]["gross_tuition"][1]) for m in mod_names]  # type: ignore[index]
    )
    mod_d_low = np.array(
        [float(MODALITY_SPECS[m]["discount"][0]) for m in mod_names]  # type: ignore[index]
    )
    mod_d_high = np.array(
        [float(MODALITY_SPECS[m]["discount"][1]) for m in mod_names]  # type: ignore[index]
    )
    mod_drop = np.array(
        [float(MODALITY_SPECS[m]["dropout"]) for m in mod_names]
    )
    mod_lms = np.array([float(MODALITY_SPECS[m]["lms"]) for m in mod_names])
    mod_delinq = np.array(
        [float(MODALITY_SPECS[m]["delinquency"]) for m in mod_names]
    )
    mod_cac_low = np.array(
        [float(MODALITY_SPECS[m]["cac"][0]) for m in mod_names]  # type: ignore[index]
    )
    mod_cac_high = np.array(
        [float(MODALITY_SPECS[m]["cac"][1]) for m in mod_names]  # type: ignore[index]
    )
    mod_semesters = np.array(
        [float(MODALITY_SPECS[m]["semesters"]) for m in mod_names]
    )
    mod_tut_prob = np.array(
        [float(MODALITY_SPECS[m]["tutoria_prob"]) for m in mod_names]
    )

    reg_names = np.array(list(REGION_SPECS.keys()))
    reg_weights = np.array([REGION_SPECS[r][0] for r in reg_names])
    reg_drop_off = np.array([REGION_SPECS[r][1] for r in reg_names])
    reg_del_off = np.array([REGION_SPECS[r][2] for r in reg_names])
    reg_lms_off = np.array([REGION_SPECS[r][3] for r in reg_names])

    area_names = np.array(list(AREA_SPECS.keys()))
    area_weights = np.array([AREA_SPECS[a][0] for a in area_names])
    area_drop_off = np.array([AREA_SPECS[a][1] for a in area_names])
    area_tuition_mult = np.array([AREA_SPECS[a][2] for a in area_names])

    mod_idx = rng.choice(len(mod_names), size=n_cohorts, p=mod_weights)
    reg_idx = rng.choice(len(reg_names), size=n_cohorts, p=reg_weights)
    area_idx = rng.choice(len(area_names), size=n_cohorts, p=area_weights)

    alunos = np.rint(
        rng.uniform(mod_s_low[mod_idx], mod_s_high[mod_idx])
    ).astype(int)
    mensalidade_bruta = np.rint(
        rng.uniform(mod_t_low[mod_idx], mod_t_high[mod_idx])
        * area_tuition_mult[area_idx]
    ).astype(int)
    desconto_bolsa = np.round(
        rng.uniform(mod_d_low[mod_idx], mod_d_high[mod_idx]), 1
    )
    ticket_liquido = np.rint(
        mensalidade_bruta * (1.0 - desconto_bolsa / 100.0)
    ).astype(int)

    possui_tutoria = (rng.random(n_cohorts) < mod_tut_prob[mod_idx]).astype(
        int
    )
    tut_bool = possui_tutoria.astype(bool)

    tutoria_lms_boost = np.where(tut_bool, 14.5, -4.2)
    tutoria_drop_impact = np.where(tut_bool, -8.6, 2.9)

    lms_score = np.round(
        np.clip(
            mod_lms[mod_idx]
            + reg_lms_off[reg_idx]
            + tutoria_lms_boost
            + rng.uniform(-10.0, 10.0, size=n_cohorts),
            24.0,
            96.0,
        ),
        1,
    )
    lms_penalty = np.select(
        [lms_score < 55.0, lms_score < 70.0],
        [5.2, 1.4],
        default=-2.8,
    )

    evasao_pct = np.round(
        np.clip(
            mod_drop[mod_idx]
            + reg_drop_off[reg_idx]
            + area_drop_off[area_idx]
            + tutoria_drop_impact
            + lms_penalty
            + rng.uniform(-4.25, 4.25, size=n_cohorts),
            4.5,
            42.0,
        ),
        1,
    )
    inadimplencia_pct = np.round(
        np.clip(
            mod_delinq[mod_idx]
            + reg_del_off[reg_idx]
            + np.where(tut_bool, -1.4, 0.8)
            + rng.uniform(-2.9, 2.9, size=n_cohorts),
            2.0,
            22.5,
        ),
        1,
    )
    aprovacao_pct = np.round(
        np.clip(
            52.0
            + lms_score * 0.44
            + rng.uniform(-4.5, 4.5, size=n_cohorts),
            54.0,
            97.5,
        ),
        1,
    )
    nps_academico = np.round(
        np.clip(
            18.0
            + lms_score * 0.65
            - evasao_pct * 0.72
            - inadimplencia_pct * 0.45
            + np.where(tut_bool, 7.5, 0.0)
            + rng.uniform(-5.0, 5.0, size=n_cohorts),
            -12.0,
            84.0,
        ),
        1,
    )

    cac_aluno = np.rint(
        rng.uniform(mod_cac_low[mod_idx], mod_cac_high[mod_idx])
    ).astype(int)
    retention_sem = np.clip(1.0 - evasao_pct / 100.0, 0.45, 0.96)
    expected_semesters = np.clip(
        mod_semesters[mod_idx] * (retention_sem ** 1.35),
        1.3,
        mod_semesters[mod_idx],
    )
    ltv_aluno = np.rint(
        ticket_liquido
        * expected_semesters
        * 6.0
        * (1.0 - inadimplencia_pct / 100.0)
        * 0.64
    ).astype(int)
    ltv_cac = np.round(ltv_aluno / cac_aluno, 2)

    receita_anual = np.rint(alunos * ticket_liquido * 12).astype(int)
    perda_evasao = np.rint(
        receita_anual * (evasao_pct / 100.0) * 0.68
    ).astype(int)
    perda_inadimplencia = np.rint(
        receita_anual * (inadimplencia_pct / 100.0) * 0.75
    ).astype(int)
    dreno_total = perda_evasao + perda_inadimplencia

    id_turma = np.array([f"EDU-{9001 + idx}" for idx in range(n_cohorts)])

    return pd.DataFrame(
        {
            "id_turma": id_turma,
            "modalidade": mod_names[mod_idx],
            "regiao": reg_names[reg_idx],
            "area_conhecimento": area_names[area_idx],
            "alunos_matriculados": alunos,
            "mensalidade_bruta_rs": mensalidade_bruta,
            "desconto_bolsa_pct": desconto_bolsa,
            "ticket_liquido_rs": ticket_liquido,
            "receita_anual_liquida_rs": receita_anual,
            "taxa_evasao_semestral_pct": evasao_pct,
            "tier_evasao": classify_dropout_tiers(evasao_pct),
            "engajamento_lms_score": lms_score,
            "tier_engajamento_lms": classify_lms_tiers(lms_score),
            "taxa_aprovacao_disciplinas_pct": aprovacao_pct,
            "taxa_inadimplencia_pct": inadimplencia_pct,
            "nps_academico": nps_academico,
            "possui_tutoria_ativa": possui_tutoria,
            "cac_por_aluno_rs": cac_aluno,
            "ltv_por_aluno_rs": ltv_aluno,
            "ltv_cac_ratio": ltv_cac,
            "tier_unit_economics": classify_unit_economics_tiers(ltv_cac),
            "perda_evasao_anual_rs": perda_evasao,
            "perda_inadimplencia_anual_rs": perda_inadimplencia,
            "dreno_receita_total_rs": dreno_total,
        }
    )


def load_or_generate_dataset(
    csv_path: Path = DEFAULT_DATASET_PATH,
) -> pd.DataFrame:
    """Carrega a base calibrada existente ou gera uma nova se ausente."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = build_edtech_dataset()
    df["possui_tutoria_ativa"] = df["possui_tutoria_ativa"].astype(int)
    return df


# =============================================================================
# 4. APURAÇÃO DE KPIS, PERGUNTAS DE NEGÓCIO & SIMULADOR VETORIZADO
# =============================================================================


def compute_executive_kpis(df: pd.DataFrame) -> ExecutiveKPIs:
    """Calcula KPIs consolidados ponderados por base de alunos matriculados."""
    total_alunos = int(df["alunos_matriculados"].sum())
    receita_total = float(df["receita_anual_liquida_rs"].sum())
    weights = df["alunos_matriculados"].to_numpy(dtype=float)

    evasao_media = float(
        np.average(df["taxa_evasao_semestral_pct"], weights=weights)
    )
    lms_medio = float(
        np.average(df["engajamento_lms_score"], weights=weights)
    )
    inad_media = float(
        np.average(df["taxa_inadimplencia_pct"], weights=weights)
    )
    nps_medio = float(np.average(df["nps_academico"], weights=weights))
    cac_medio = float(np.average(df["cac_por_aluno_rs"], weights=weights))
    ltv_medio = float(np.average(df["ltv_por_aluno_rs"], weights=weights))

    tutoria_mask = df["possui_tutoria_ativa"].astype(bool)
    alunos_tutoria = int(df.loc[tutoria_mask, "alunos_matriculados"].sum())

    return ExecutiveKPIs(
        total_turmas=len(df),
        total_alunos=total_alunos,
        receita_anual_liquida_rs=receita_total,
        ticket_liquido_medio_rs=receita_total / (total_alunos * 12),
        taxa_evasao_media_pct=evasao_media,
        turmas_evasao_critica=int(
            (df["tier_evasao"] == "Evasão Crítica (> 22%)").sum()
        ),
        engajamento_lms_medio=lms_medio,
        turmas_lms_critico=int(
            (df["tier_engajamento_lms"] == "Engajamento Crítico (< 55)").sum()
        ),
        taxa_inadimplencia_media_pct=inad_media,
        cobertura_tutoria_pct=(alunos_tutoria / total_alunos) * 100.0,
        ltv_cac_medio=ltv_medio / cac_medio,
        nps_academico_medio=nps_medio,
        perda_evasao_total_rs=float(df["perda_evasao_anual_rs"].sum()),
        perda_inadimplencia_total_rs=float(
            df["perda_inadimplencia_anual_rs"].sum()
        ),
        dreno_receita_total_rs=float(df["dreno_receita_total_rs"].sum()),
    )


def simulate_full_retention_plan(
    df: pd.DataFrame,
    config: Optional[EduRetainConfig] = None,
) -> Dict[str, float]:
    """Simula de forma vetorizada a Blindagem Acadêmica Completa (12 meses)."""
    cfg = config or EduRetainConfig()

    ev = df["taxa_evasao_semestral_pct"].to_numpy(dtype=float)
    lms = df["engajamento_lms_score"].to_numpy(dtype=float)
    inad = df["taxa_inadimplencia_pct"].to_numpy(dtype=float)
    aprov = df["taxa_aprovacao_disciplinas_pct"].to_numpy(dtype=float)
    mod = df["modalidade"].to_numpy()
    p_ev = df["perda_evasao_anual_rs"].to_numpy(dtype=float)
    p_in = df["perda_inadimplencia_anual_rs"].to_numpy(dtype=float)
    ltv = df["ltv_por_aluno_rs"].to_numpy(dtype=float)
    cac = df["cac_por_aluno_rs"].to_numpy(dtype=float)
    alunos = df["alunos_matriculados"].to_numpy(dtype=float)
    tut_bool = df["possui_tutoria_ativa"].astype(bool).to_numpy()

    # Alavanca 1: Alerta Preditivo LMS + Tutoria Ativa
    elig_tut = (~tut_bool) & (
        (ev >= cfg.tutoria_dropout_trigger_pct)
        | (lms < cfg.tutoria_lms_trigger_score)
    )
    share_tut = np.where(
        mod == "EAD 100% Digital",
        cfg.tutoria_capture_ead,
        cfg.tutoria_capture_default,
    )
    saved_dropout = np.where(elig_tut, p_ev * share_tut, 0.0)
    ev_proj = np.where(
        elig_tut,
        np.maximum(cfg.tutoria_dropout_floor_pct, ev * (1.0 - share_tut)),
        ev,
    )
    ltv_factor = np.ones_like(ev) + np.where(
        elig_tut, share_tut * cfg.tutoria_ltv_multiplier, 0.0
    )

    # Alavanca 2: Régua de Renegociação Flexível & Pix Recorrente
    elig_pix = inad >= cfg.delinquency_trigger_pct
    rec_share = np.where(
        inad >= cfg.delinquency_high_pct,
        cfg.delinquency_capture_high,
        cfg.delinquency_capture_base,
    )
    recovered_delinq = np.where(elig_pix, p_in * rec_share, 0.0)
    ltv_factor = ltv_factor + np.where(
        elig_pix, cfg.delinquency_ltv_uplift, 0.0
    )

    # Alavanca 3: Trilha de Nivelamento Adaptativo (Anti-DP)
    elig_niv = (lms < cfg.nivelamento_lms_trigger_score) | (
        aprov < cfg.nivelamento_approval_trigger_pct
    )
    adapt_share = np.where(
        lms < cfg.nivelamento_lms_critical_score,
        cfg.nivelamento_capture_critical,
        cfg.nivelamento_capture_base,
    )
    adaptive_gain = np.where(elig_niv, p_ev * adapt_share, 0.0)
    ev_proj = np.where(
        elig_niv,
        np.maximum(
            cfg.nivelamento_dropout_floor_pct,
            ev_proj
            * (1.0 - adapt_share * cfg.nivelamento_dropout_reduction_factor),
        ),
        ev_proj,
    )
    ltv_factor = ltv_factor + np.where(
        elig_niv, adapt_share * cfg.nivelamento_ltv_multiplier, 0.0
    )

    econ_tutoria = float(saved_dropout.sum())
    econ_inad = float(recovered_delinq.sum())
    econ_niv = float(adaptive_gain.sum())
    economia_total = econ_tutoria + econ_inad + econ_niv

    investment = float(
        elig_tut.sum() * cfg.cost_tutoria_per_cohort_rs
        + elig_pix.sum() * cfg.cost_regua_pix_per_cohort_rs
        + elig_niv.sum() * cfg.cost_nivelamento_per_cohort_rs
    )
    ganho_liquido = economia_total - investment
    impacted = int((elig_tut | elig_pix | elig_niv).sum())
    total_alunos = float(alunos.sum())

    return {
        "evasao_projetada_pct": float((ev_proj * alunos).sum() / total_alunos),
        "ltv_cac_projetado": float(
            (ltv * ltv_factor * alunos).sum() / (cac * alunos).sum()
        ),
        "economia_tutoria_rs": econ_tutoria,
        "economia_inadimplencia_rs": econ_inad,
        "economia_nivelamento_rs": econ_niv,
        "economia_total_rs": economia_total,
        "investimento_ano1_rs": investment,
        "ganho_liquido_ano1_rs": ganho_liquido,
        "payback_meses": (investment / economia_total) * 12.0
        if economia_total > 0
        else 0.0,
        "roi_ano1_multiplo": economia_total / investment
        if investment > 0
        else 0.0,
        "turmas_impactadas": float(impacted),
    }


def _weighted_group_summary(
    df: pd.DataFrame, group_col: str
) -> pd.DataFrame:
    """Agrupa métricas acadêmicas e Unit Economics ponderadas por alunos."""
    work = df.copy()
    w = work["alunos_matriculados"].astype(float)
    work["w_evasao"] = work["taxa_evasao_semestral_pct"] * w
    work["w_lms"] = work["engajamento_lms_score"] * w
    work["w_ltv"] = work["ltv_por_aluno_rs"] * w
    work["w_cac"] = work["cac_por_aluno_rs"] * w

    summary = work.groupby(group_col, as_index=False).agg(
        turmas=("id_turma", "count"),
        alunos=("alunos_matriculados", "sum"),
        w_evasao=("w_evasao", "sum"),
        w_lms=("w_lms", "sum"),
        w_ltv=("w_ltv", "sum"),
        w_cac=("w_cac", "sum"),
        dreno_receita_rs=("dreno_receita_total_rs", "sum"),
    )
    summary["evasao_media_pct"] = (
        summary["w_evasao"] / summary["alunos"]
    ).round(1)
    summary["engajamento_lms_medio"] = (
        summary["w_lms"] / summary["alunos"]
    ).round(1)
    summary["ltv_cac_medio"] = (summary["w_ltv"] / summary["w_cac"]).round(2)
    return summary[
        [
            group_col,
            "turmas",
            "alunos",
            "evasao_media_pct",
            "engajamento_lms_medio",
            "ltv_cac_medio",
            "dreno_receita_rs",
        ]
    ]


def responder_pergunta_1(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 1: Quais modalidades concentram evasão e pressão no LTV/CAC?"""
    return (
        _weighted_group_summary(df, "modalidade")
        .sort_values("dreno_receita_rs", ascending=False)
        .reset_index(drop=True)
    )


def responder_efeito_tutoria(df: pd.DataFrame) -> pd.DataFrame:
    """Quantifica o efeito causal da Tutoria Ativa (ponderado por alunos)."""
    work = df.copy()
    work["possui_tutoria_bool"] = work["possui_tutoria_ativa"].astype(bool)
    return (
        _weighted_group_summary(work, "possui_tutoria_bool")
        .sort_values("possui_tutoria_bool")
        .reset_index(drop=True)
    )


def responder_pergunta_2(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 2: Poder preditivo do LMS sobre a evasão semestral."""
    summary = _weighted_group_summary(df, "tier_engajamento_lms")
    return summary.sort_values(
        "evasao_media_pct", ascending=False
    ).reset_index(drop=True)


def responder_pergunta_3(
    df: pd.DataFrame,
    config: Optional[EduRetainConfig] = None,
) -> Dict[str, float]:
    """Pergunta 3: ROI, payback e novo LTV/CAC da Blindagem Acadêmica."""
    return simulate_full_retention_plan(df, config=config)


def answer_business_questions(
    df: pd.DataFrame,
    config: Optional[EduRetainConfig] = None,
) -> Dict[str, Any]:
    """Consolida todas as respostas executivas para o Conselho Acadêmico."""
    return {
        "pergunta_1_modalidades": responder_pergunta_1(df),
        "pergunta_1_efeito_tutoria": responder_efeito_tutoria(df),
        "pergunta_2_poder_preditivo_lms": responder_pergunta_2(df),
        "pergunta_3_plano_blindagem": responder_pergunta_3(df, config=config),
    }


# =============================================================================
# 5. VISUALIZAÇÕES EXECUTIVAS (SEABORN 300 DPI + PLOTLY INTERATIVO)
# =============================================================================


def generate_visual_deliverables(
    df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Path]:
    """Exporta gráficos 300 DPI ponderados por alunos e painel Plotly Dark."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # Gráfico 1: Evasão ponderada por Modalidade e Presença de Tutoria Ativa
    plot_df = df.copy()
    plot_df["tutoria_label"] = np.where(
        plot_df["possui_tutoria_ativa"].astype(bool),
        "Com Tutoria Ativa",
        "Sem Tutoria Ativa",
    )
    plot_df["w_evasao"] = (
        plot_df["taxa_evasao_semestral_pct"] * plot_df["alunos_matriculados"]
    )
    grouped = plot_df.groupby(
        ["modalidade", "tutoria_label"], as_index=False
    ).agg(
        alunos=("alunos_matriculados", "sum"),
        w_evasao=("w_evasao", "sum"),
    )
    grouped["taxa_evasao_semestral_pct"] = (
        grouped["w_evasao"] / grouped["alunos"]
    )
    mod_order = [
        "EAD 100% Digital",
        "Híbrido / Semipresencial",
        "Presencial Graduação",
        "Pós-Graduação & MBA Executivo",
    ]

    fig1, ax1 = plt.subplots(figsize=(11.5, 6.0))
    sns.barplot(
        data=grouped,
        x="modalidade",
        y="taxa_evasao_semestral_pct",
        hue="tutoria_label",
        order=mod_order,
        hue_order=["Sem Tutoria Ativa", "Com Tutoria Ativa"],
        palette={
            "Sem Tutoria Ativa": "#DC2626",
            "Com Tutoria Ativa": "#7C3AED",
        },
        ax=ax1,
    )
    ax1.axhline(
        DROPOUT_CRITICAL_THRESHOLD,
        color="#991B1B",
        linestyle="--",
        linewidth=1.5,
        label="Limiar Crítico (22%)",
    )
    for container in ax1.containers[:2]:
        ax1.bar_label(
            container,
            fmt="%.1f%%",
            label_type="center",
            color="white",
            fontweight="bold",
            fontsize=9.5,
        )
    ax1.set_ylim(0, max(44.0, float(grouped["taxa_evasao_semestral_pct"].max()) + 6.0))
    ax1.set_title(
        "EduRetain — Evasão Semestral Ponderada: Efeito da Tutoria Ativa",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax1.set_xlabel("Modalidade de Ensino", fontsize=11)
    ax1.set_ylabel("Evasão Semestral Ponderada (%)", fontsize=11)
    plt.xticks(rotation=10)
    ax1.legend(title="Acompanhamento Acadêmico", loc="upper right")
    plt.tight_layout()
    chart_1 = output_dir / "01_evasao_por_modalidade_tutoria.png"
    fig1.savefig(chart_1, dpi=300)
    plt.close(fig1)

    # Gráfico 2: Engajamento LMS vs. Taxa de Evasão (Correlação Preditiva)
    fig2, ax2 = plt.subplots(figsize=(11.0, 6.0))
    sns.scatterplot(
        data=df,
        x="engajamento_lms_score",
        y="taxa_evasao_semestral_pct",
        hue="modalidade",
        size="dreno_receita_total_rs",
        sizes=(30, 320),
        alpha=0.78,
        ax=ax2,
    )
    ax2.axvline(
        LMS_CRITICAL_THRESHOLD,
        color="#D97706",
        linestyle="--",
        linewidth=1.4,
        label="Zona LMS Crítica (< 55 pts)",
    )
    ax2.axhline(
        DROPOUT_CRITICAL_THRESHOLD,
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label="Evasão Crítica (> 22%)",
    )
    ax2.set_title(
        "Correlação Preditiva: Engajamento no LMS vs. Taxa de Evasão Semestral",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax2.set_xlabel("Índice de Engajamento LMS (0 - 100)", fontsize=11)
    ax2.set_ylabel("Taxa de Evasão Semestral (%)", fontsize=11)
    ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    plt.tight_layout()
    chart_2 = output_dir / "02_lms_vs_evasao_correlacao.png"
    fig2.savefig(chart_2, dpi=300)
    plt.close(fig2)

    # Gráfico 3: Painel Interativo Plotly (Matriz LTV/CAC vs. Dreno Anual)
    plotly_df = df.copy()
    plotly_df["tutoria_status"] = np.where(
        plotly_df["possui_tutoria_ativa"].astype(bool),
        "Com Tutoria Ativa",
        "Sem Tutoria Ativa",
    )
    fig_plotly = px.scatter(
        plotly_df,
        x="ltv_cac_ratio",
        y="taxa_evasao_semestral_pct",
        size="dreno_receita_total_rs",
        color="modalidade",
        hover_name="id_turma",
        hover_data=[
            "regiao",
            "area_conhecimento",
            "engajamento_lms_score",
            "taxa_inadimplencia_pct",
            "tutoria_status",
            "dreno_receita_total_rs",
        ],
        title=(
            "EduRetain Analytics — Matriz Executiva de Unit Economics "
            "(LTV/CAC) vs. Evasão Semestral"
        ),
        labels={
            "ltv_cac_ratio": "Relação LTV / CAC (x)",
            "taxa_evasao_semestral_pct": "Taxa de Evasão Semestral (%)",
            "dreno_receita_total_rs": "Dreno Anual de Receita (R$)",
        },
        template="plotly_dark",
    )
    fig_plotly.add_vline(
        x=LTV_CAC_HEALTHY_THRESHOLD,
        line_dash="dash",
        line_color="#10B981",
        annotation_text="Meta Saudável LTV/CAC >= 3,0x",
    )
    html_path = output_dir / "03_matriz_retencao_ltv_cac_interativa.html"
    fig_plotly.write_html(str(html_path), include_plotlyjs="cdn")

    return {
        "evasao_modalidade_chart": chart_1,
        "lms_correlacao_chart": chart_2,
        "matriz_ltv_cac_html": html_path,
    }


# =============================================================================
# 6. ORQUESTRADOR PRINCIPAL & STORYTELLING EXECUTIVO
# =============================================================================


def main() -> None:
    """Executa o pipeline completo sem sobrescrever a base calibrada."""
    print("=" * 78)
    print("EDURETAIN ANALYTICS: EVASÃO ACADÊMICA, ENGAJAMENTO LMS & LTV/CAC")
    print("=" * 78)

    df = load_or_generate_dataset()
    kpis = compute_executive_kpis(df)
    plan = simulate_full_retention_plan(df)

    print(
        f"\n[RESUMO EXECUTIVO] {kpis.total_turmas} turmas | "
        f"{kpis.total_alunos:,} alunos | "
        f"Receita Líquida: R$ {kpis.receita_anual_liquida_rs / 1e6:.2f}M"
    )
    print(
        f"  - Evasão Semestral Média:  {kpis.taxa_evasao_media_pct:.1f}% "
        f"({kpis.turmas_evasao_critica} turmas críticas > 22%)"
    )
    print(
        f"  - Engajamento LMS Médio:   {kpis.engajamento_lms_medio:.1f} pts "
        f"({kpis.turmas_lms_critico} turmas críticas < 55)"
    )
    print(
        f"  - Dreno de Receita/Ano:    R$ {kpis.dreno_receita_total_rs / 1e6:.2f}M "
        f"(Evasão: R$ {kpis.perda_evasao_total_rs / 1e6:.2f}M | "
        f"Inadimplência: R$ {kpis.perda_inadimplencia_total_rs / 1e6:.2f}M)"
    )
    print(
        f"  - LTV/CAC Médio Global:    {kpis.ltv_cac_medio:.2f}x | "
        f"Inadimplência: {kpis.taxa_inadimplencia_media_pct:.1f}% | "
        f"Tutoria Ativa: {kpis.cobertura_tutoria_pct:.1f}%"
    )

    print("\n[SIMULAÇÃO BLINDAGEM ACADÊMICA COMPLETA — 12 MESES]")
    print(
        f"  - Evasão Projetada:        {plan['evasao_projetada_pct']:.1f}% | "
        f"LTV/CAC Projetado: {plan['ltv_cac_projetado']:.2f}x | "
        f"Turmas Impactadas: {int(plan['turmas_impactadas'])}"
    )
    print(
        f"  - Economia Bruta Anual:    R$ {plan['economia_total_rs'] / 1e6:.2f}M | "
        f"Investimento Ano 1: R$ {plan['investimento_ano1_rs'] / 1e6:.2f}M"
    )
    print(
        f"  - Ganho Líquido Ano 1:     R$ {plan['ganho_liquido_ano1_rs'] / 1e6:.2f}M | "
        f"Payback: {plan['payback_meses']:.1f} meses | "
        f"ROI: {plan['roi_ano1_multiplo']:.2f}x"
    )

    generate_visual_deliverables(df, OUTPUT_DIR)
    print(
        f"\n[OK] Relatórios visuais exportados em: {OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()
