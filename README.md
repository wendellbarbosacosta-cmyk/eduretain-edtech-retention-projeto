# 🎓 EduRetain Analytics — Retenção Acadêmica, Evasão (Dropout), Engajamento LMS & LTV/CAC

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Vectorized-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-300%20DPI%20Charts-4C72B0?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20LTV%2FCAC-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/eduretain-edtech-retention-projeto/actions/workflows/ci.yml/badge.svg)](https://github.com/wendellbarbosacosta-cmyk/eduretain-edtech-retention-projeto/actions/workflows/ci.yml)
![PEP 8](https://img.shields.io/badge/Code%20Style-PEP%208-10B981?style=for-the-badge)
![EdTech](https://img.shields.io/badge/Segmento-EdTech%20%26%20Ensino%20Superior-7C3AED?style=for-the-badge)

> **Projeto Executivo de Portfólio em Data Analytics — Segmento de EdTech & Ensino Superior Privado.**  
> Diagnóstico completo sobre **500 turmas/coortes acadêmicas** (**70.954 alunos matriculados** e **R$ 555,98 milhões** em Receita Líquida Anual), conectando telemetria de engajamento no LMS, risco de evasão semestral, inadimplência de mensalidades e sustentabilidade de Unit Economics (**LTV/CAC**).

---

## 📌 1. Contexto do Problema de Negócio

Instituições de Ensino Superior (IES) privadas e plataformas EdTech enfrentam uma compressão severa de margem operacional: o custo de aquisição de alunos (**CAC**) em mídia paga e polos parceiros cresce ano após ano, enquanto a **evasão precoce (dropout semestral)** e a **inadimplência educacional** drenam a receita antes que o aluno complete o ciclo de amortização.

Na operação auditada (**EduRetain**), identificou-se um **dreno anual evitável de R$ 112,55 milhões** (20,2% de toda a receita líquida anual), impulsionado por três gargalos estruturais:
1. **Evasão Crítica concentrada no EAD 100% Digital:** A modalidade EAD responde por 50,8% da base de alunos (36.054 estudantes), mas opera com **31,5% de evasão semestral** e **LTV/CAC de 2,80x** — abaixo do patamar saudável de mercado (`>= 3,0x`).
2. **Sinal Silencioso no LMS sem Ação Preventiva:** Apenas **31,1%** dos alunos contam com **Tutoria Ativa**. Nas **117 turmas com Engajamento LMS Crítico (< 55 pontos)**, a evasão explode para **35,7%** (4,2x superior às turmas de alto engajamento).
3. **Inadimplência de Mensalidades em Polos Regionais:** A inadimplência média de **10,7%** gera perda líquida de **R$ 41,85 milhões/ano**, com pressão aguda nos polos do **Nordeste (12,4%)** e **Rio de Janeiro & ES (11,8%)**.

---

## 📊 2. KPIs Principais Analisados & Regras de Negócio

| Indicador Executivo (KPI) | Valor Auditado | Regra de Negócio / Benchmark de Mercado |
| :--- | :---: | :--- |
| **Base Auditada & Receita Líquida** | **70.954 alunos \| R$ 555,98M** | 500 turmas (`EDU-9001` a `EDU-9500`) • Ticket Líquido R$ 652,98/mês |
| **Taxa de Evasão Semestral Média** | **24,1%** | Saudável `< 14%` \| Atenção `14%–22%` \| **Crítica `> 22%`** (250 turmas) |
| **Dreno Total de Receita / Ano** | **R$ 112,55M** | Perda Evasão (`R$ 70,69M`) + Inadimplência Líquida (`R$ 41,85M`) |
| **Índice de Engajamento LMS** | **63,3 / 100** | **Crítico `< 55`** (117 turmas) \| Moderado `55–74` \| Alto `>= 75` |
| **Relação LTV / CAC Média** | **5,05x** *(EAD: 2,80x)* | **Meta Saudável `>= 3,0x`** \| Pressão `2,0x–2,99x` \| Destruição `< 2,0x` |
| **Inadimplência & Tutoria Ativa** | **10,7% \| 31,1% Tutoria Ativa** | Aprovação média `79,8%` • NPS Acadêmico atual `39,3` |

---

## 🔍 3. Storytelling Executivo — Respostas às 3 Perguntas Críticas

### Pergunta Crítica 1: Quais modalidades e polos concentram evasão crítica e comprimem o LTV/CAC — e qual o efeito causal da Tutoria Ativa?
- **EAD 100% Digital** lidera o risco com **31,5% de evasão semestral**, **R$ 41,06M/ano** de dreno financeiro e **LTV/CAC de 2,80x** (única modalidade em zona de Pressão de Margem abaixo de `3,0x`).
- **Híbrido / Semipresencial** (evasão de **20,0%**, dreno de **R$ 25,97M**) e **Presencial Graduação** (dreno de **R$ 30,20M** impulsionado pelo ticket alto e inadimplência) completam o núcleo de prioridade.
- Regionalmente, **São Paulo (R$ 32,93M)**, **Nordeste Polos Digitais (R$ 29,55M | evasão 26,1%)** e **RJ/ES (R$ 23,56M | evasão 25,8%)** concentram **76,4%** de todo o vazamento de receita.
- **Prova Causal da Tutoria Ativa:** Turmas com Tutoria Ativa (`173` turmas) registram evasão de apenas **11,9%**, engajamento LMS de **78,4 pts** e **LTV/CAC de 6,31x** — contra **29,6% de evasão**, **56,5 pts no LMS** e **LTV/CAC de 4,37x** nas turmas sem tutoria (**queda estrutural de -17,6 p.p. na evasão**).

### Pergunta Crítica 2: Quanto do dreno anual vem de Evasão Precoce vs. Inadimplência, e qual o poder preditivo do LMS?
- Dos **R$ 112,55M/ano** em dreno de receita, **R$ 70,69M (62,8%)** decorrem diretamente da **evasão semestral** e **R$ 41,85M (37,2%)** vêm da **inadimplência acima de 60 dias**.
- O engajamento no LMS atua como **termômetro antecipado de trancamento**: as **117 turmas em Engajamento Crítico (< 55 pts)** apresentam taxa de evasão de **35,7%**, frente a apenas **8,4%** nas **141 turmas com Alto Engajamento (>= 75 pts)** — uma disparidade de **4,2x**.

### Pergunta Crítica 3: Qual o retorno financeiro, Payback e impacto no LTV/CAC ao ativar o plano completo de Blindagem Acadêmica?
A simulação What-If combinando as 3 alavancas sobre **426 turmas elegíveis** projeta em 12 meses:
1. **Alerta Preditivo LMS + Tutoria Ativa:** salva **R$ 17,06M/ano** em mensalidades retidas.
2. **Régua de Renegociação Flexível & Pix Recorrente:** recupera **R$ 14,10M/ano** da inadimplência.
3. **Trilha de Nivelamento Adaptativo (Anti-DP):** evita **R$ 9,66M/ano** adicionais de evasão acadêmica.

- **Economia Bruta Total:** **+R$ 40,82M/ano**
- **Investimento Ano 1 (CAPEX + OPEX):** **R$ 16,66M**
- **Ganho Líquido no Ano 1:** **+R$ 24,16M**
- **Payback & ROI Ano 1:** **4,9 meses** • **ROI de 2,45x**
- **Transformação Operacional:** Evasão cai de **24,1% para 15,7% (-8,3 p.p.)**, Inadimplência recua de **10,7% para 6,9%**, **LTV/CAC salta de 5,05x para 6,02x** e o **NPS Acadêmico avança de 39,3 para 52,1**.

---

## 🖼️ 4. Principais Insights Visuais Gerados pelo Pipeline Python

### Evasão Semestral Ponderada por Modalidade e Tutoria Ativa
![Evasão por Modalidade e Tutoria Ativa](./relatorios_edtech_retencao/01_evasao_por_modalidade_tutoria.png)

### Correlação Preditiva: Engajamento no LMS vs. Taxa de Evasão
![Correlação Engajamento LMS vs Evasão](./relatorios_edtech_retencao/02_lms_vs_evasao_correlacao.png)

> 📊 **Painel Interativo de Unit Economics:** Abra [`03_matriz_retencao_ltv_cac_interativa.html`](./relatorios_edtech_retencao/03_matriz_retencao_ltv_cac_interativa.html) no navegador para explorar a matriz Plotly Dark (*LTV/CAC × Evasão Semestral × Dreno de Receita em R$*).

Artefatos e base analítica do repositório:
1. **`dataset_edtech_retencao_turmas.csv`:** Base calibrada auditada com 500 turmas (`id_turma` de `EDU-9001` a `EDU-9500`) e 24 colunas prontas para BI.
2. **`01_evasao_por_modalidade_tutoria.png` (Seaborn 300 DPI):** Comparativo ponderado por alunos demonstrando a queda estrutural de `-17,6 p.p.` na evasão quando a Tutoria Ativa está presente.
3. **`02_lms_vs_evasao_correlacao.png` (Seaborn 300 DPI):** Mapa de dispersão com linhas de corte gerenciais (`LMS < 55` e `Evasão > 22%`) evidenciando o agrupamento de alto dreno no quadrante superior esquerdo.
4. **`03_matriz_retencao_ltv_cac_interativa.html` (Plotly Dark Interativo):** Matriz interativa de **LTV/CAC vs. Evasão Semestral** dimensionada pelo dreno anual por turma, com filtro dinâmico por modalidade e linha de meta `>= 3,0x`.

---

## 🚀 5. Próximos Passos — Fase 2 do Projeto (Roadmap de Evolução)

Para evoluir o **EduRetain Analytics** de diagnóstico descritivo/prescritivo para uma plataforma operacional em tempo real (Fase 2), recomenda-se:
1. **Modelagem Preditiva Individual de Dropout (XGBoost / LightGBM + SHAP):** Descer da granularidade de turma para predição em nível de RA (aluno) utilizando frequência semanal no LMS, atraso na entrega de avaliações e histórico de boletos vencidos, disparando alertas de risco em D+15 de inatividade.
2. **Análise de Sobrevivência (Kaplan-Meier & Cox Proportional Hazards):** Mapear exatamente em qual semana letiva ocorre o pico de trancamento por curso (ex.: semana 6 pós-primeira prova de Cálculo/Algoritmos) para calibrar microintervenções antes da prova substitutiva.
3. **Orquestração Automatizada via CRM Educacional (Webhook + WhatsApp API):** Integrar o score de risco LMS ao CRM de Sucesso do Aluno e à régua de cobrança Pix Recorrente, medindo o ganho incremental real por meio de **Testes A/B (Grupo Controle vs. Intervenção)** a cada ciclo de rematrícula.
4. **Otimização Dinâmica de Bolsas & Pricing (Elasticidade de Ticket Líquido):** Modelar a elasticidade de retenção por faixa de desconto comercial para evitar concessão excessiva de bolsas em cursos de alta demanda e redirecionar verba para retenção de veteranos.

---

## ⚙️ 6. Como Executar Localmente

```bash
# 1. Clonar o repositório dedicado
git clone https://github.com/wendellbarbosacosta-cmyk/eduretain-edtech-retention-projeto.git
cd eduretain-edtech-retention-projeto

# 2. Instalar dependências do ambiente Python
pip install -r requirements.txt

# 3. Executar a suíte completa de testes unitários (10 testes)
pytest -v

# 4. Executar o pipeline analítico (PEP 8, 300 DPI + HTML Plotly)
python pipeline_edtech_retention_analytics.py
```

---

## Autor

**Wendell Barbosa**  
Senior Data Analyst & Analytics Engineer  
GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)

---

## Auditoria e Certificação Técnica (17/12/2026)

- **Alinhamento de Schema & Correção de Bugs:** Correção dos identificadores de coluna para o schema calibrado (`id_turma` e `taxa_aprovacao_disciplinas_pct`), preservação da base original sem sobrescrita (`load_or_generate_dataset`) e conversão explícita `possui_tutoria_ativa.astype(bool)` para evitar falha de indexação em coluna inteira `0/1` (`KeyError` em `df.loc`).
- **Vetorização Integral (NumPy / Pandas):** Substituição completa dos loops em `build_edtech_dataset` e `simulate_full_retention_plan` (`itertuples`) por operações vetorizadas (`np.select`, `np.where`, máscaras booleanas), configuração imutável via `@dataclass(frozen=True)` (`EduRetainConfig`) e backend headless `matplotlib.use("Agg")` com proteção UTF-8 em `stdout`.
- **Consistência Estatística & Visual:** Cálculo de médias ponderadas por alunos matriculados no gráfico `01_evasao_por_modalidade_tutoria.png` e rotulagem legível para `Sem Tutoria Ativa` vs. `Com Tutoria Ativa`.
- **Qualidade & CI/CD:** Suíte de **10 testes unitários** validados com **Pytest** e pipeline de Integração Contínua automatizado via **GitHub Actions** em repositório público dedicado.
