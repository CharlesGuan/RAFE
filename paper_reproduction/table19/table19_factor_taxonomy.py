"""
Table 19 (Appendix F, tab:taxonomy) — Full factor taxonomy.

Counts TASK12 extraction records with a non-empty original_quote across
all 2,230 filings from 62 S&P 500 IT-sector tickers (January 2015 – June 2025).

Note on ticker universe
-----------------------
Evidence was extracted from 62 tickers.  The 13 not used in experiments
(CTSH, EPAM, FICO, GDDY, HPQ, IBM, INTC, IT, JBL, NTAP, ORCL, SMCI, SWKS)
are excluded from model evaluation because their sentiment scoring step was
never completed — either the job was never run, produced empty outputs, or
stopped before reaching the 2024–2025 test window — leaving them with no
usable labels in the evaluation period.  Table 19 covers all 62 tickers
(grand total = 24,856 records, 2,230 filings).

Verified: 2026-05-18
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_REPRODUCE_ROOT = _HERE.parent
_LEGACY_DATA_DIR = _REPRODUCE_ROOT.parent / "data"
_PACKAGE_DATA_DIR = _REPRODUCE_ROOT / "data"
_ENV_DATA_DIR = os.getenv("RAFE_DATA_DIR")
DATA_DIR = Path(_ENV_DATA_DIR) if _ENV_DATA_DIR else (
    _PACKAGE_DATA_DIR if _PACKAGE_DATA_DIR.exists() else _LEGACY_DATA_DIR
)
EXTRACT_DIR = DATA_DIR / "Extract"
OUTPUT_DIR = _HERE / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Full 68-subfactor taxonomy (order matches paper appendix)
# ---------------------------------------------------------------------------
TAXONOMY = {
    "tech_infra_platforms": [
        ("ecosystem_control",         "Control over silicon/infra/software/distribution layers"),
        ("compute_intensity",         "AI/datacenter demand driving workload growth"),
        ("platform_dependency",       "Dependency on hyperscalers, OEMs, or platform gatekeepers"),
        ("customer_concentration",    "Revenue concentration among large customers"),
        ("capital_allocation_signal", "M&A vs. buyback vs. R&D capital deployment rationale"),
    ],
    "ai_infrastructure_cycle": [
        ("ai_datacenter_buildout",    "Capex cycle exposure from AI datacenter build-outs"),
        ("inference_vs_training_mix", "Shift between AI training vs. inference workloads"),
        ("supply_constraints_ai",     "HBM/packaging/substrate/foundry bottlenecks"),
        ("hyperscaler_concentration", "Revenue exposure to large AI infrastructure buyers"),
        ("ai_monetization_realism",   "Real vs. pilot/narrative AI revenue"),
    ],
    "product_platform_evolution": [
        ("roadmap_conviction",     "Next-gen product cycle visibility and revenue contribution"),
        ("attach_rate_expansion",  "Cross-sell/suite expansion within installed base"),
        ("ecosystem_lockin",       "Switching costs, interoperability, and stickiness"),
        ("platform_unification",   "Integrated platform vs. point-solution strategy"),
        ("r_and_d_intensity",      "R&D spend intensity and innovation prioritization"),
    ],
    "pricing_and_margin_power": [
        ("infrastructure_pricing", "Pricing power in mission-critical silicon/enterprise software"),
        ("silicon_asp_mix",        "ASP expansion from mix shift to premium silicon/tiers"),
        ("cost_curve_advantage",   "Process-node leadership, scale economics, software leverage"),
        ("gross_margin_mix",       "Margin expansion/compression from product mix or AI workloads"),
    ],
    "capital_intensity_and_cycle": [
        ("capex_signal",               "Capex trends and strategic purpose"),
        ("cyclicality_exposure",       "Semiconductor/enterprise IT/hardware spending cycle exposure"),
        ("inventory_normalization",    "Inventory levels, channel digestion, normalization"),
        ("working_capital_discipline", "Working capital management and cash conversion"),
    ],
    "m_and_a_and_corpdev": [
        ("strategic_stack_expansion",  "Vertical/horizontal acquisitions within the tech stack"),
        ("ai_capability_acquisition",  "AI capabilities, proprietary data, or model development acquired"),
        ("integration_execution_risk", "Integration risk, restructuring costs, operational friction"),
        ("inorganic_growth_mix",       "Inorganic vs. organic growth proportion"),
        ("divestiture_focus",          "Portfolio pruning and strategic divestitures"),
        ("synergy_realization",        "Expected or realized revenue/cost synergies"),
    ],
    "structural_risks_tech": [
        ("export_controls_silicon",    "Export controls and geopolitical restrictions on advanced chips"),
        ("open_source_disruption",     "Open-source competition threatening pricing or monetization"),
        ("platform_policy_risk",       "App store/cloud marketplace/ecosystem governance changes"),
        ("supply_chain_concentration", "Geographic supplier concentration and mitigation"),
    ],
    "go_to_market_and_distribution": [
        ("sales_cycle_duration",         "Sales cycle length, deal timing, and procurement friction"),
        ("partner_channel_leverage",     "Channel/SI/MSP reliance, margin, and customer control"),
        ("marketplace_take_rates",       "Cloud marketplace contribution, take rates, and constraints"),
        ("public_sector_procurement",    "Government exposure, procurement cycles, compliance requirements"),
        ("sales_productivity_unit_econ", "Rep ramp, quota attainment, CAC payback trends"),
    ],
    "competitive_dynamics_and_substitution": [
        ("competitive_displacement",        "Competitive wins/losses and displacement evidence"),
        ("bundle_vs_best_of_breed",         "Customer shift toward bundled suites vs. point tools"),
        ("hyperscaler_native_substitution", "Competition from hyperscaler-native products"),
        ("price_competition_discounting",   "Competitive pricing pressure, discounting, deal term changes"),
        ("adjacent_entrants_new_modes",     "New entrants or architectural shifts threatening relevance"),
    ],
    "security_privacy_and_resilience": [
        ("breach_incident_history",    "Security incidents, remediation, and customer/financial impact"),
        ("uptime_outages_sla_risk",    "Outages, SLA performance, and reliability investments"),
        ("data_residency_and_privacy", "Data residency, privacy compliance, and go-to-market constraints"),
        ("certifications_and_audits",  "SOC2/ISO/FedRAMP/PCI status, gaps, and costs"),
        ("supply_chain_security",      "SBOM, third-party vendor security, and mitigation strategies"),
    ],
    "regulatory_legal_and_antitrust": [
        ("antitrust_platform_scrutiny", "Antitrust/platform-regulation exposure and business model risk"),
        ("ai_regulation_compliance",    "AI-specific regulation (safety, transparency) and compliance cost"),
        ("privacy_enforcement_risk",    "GDPR/CCPA enforcement exposure and risk management"),
        ("ip_litigation_patents",       "Patent posture, IP litigation risk, and royalty/licensing deps"),
        ("cross_border_data_trade",     "Cross-border data transfer rules and product/regional impact"),
    ],
    "data_moat_and_ecosystem_gravity": [
        ("data_rights_access",         "Proprietary data access, customer data rights, training constraints"),
        ("developer_adoption_metrics", "API usage, SDK adoption, and developer community growth"),
        ("integration_density",        "Integration breadth/depth and its role in retention/expansion"),
        ("ecosystem_revenue_shares",   "Rev-share, fees, partner incentives, and tradeoffs"),
        ("data_feedback_loops",        "Telemetry/usage loops that improve model/product over time"),
    ],
    "financial_quality_and_balance_sheet": [
        ("liquidity_and_runway",               "Cash, revolver, and downside runway under stress"),
        ("debt_maturity_interest_sensitivity", "Debt maturities, refinancing risk, and rate sensitivity"),
        ("stock_based_comp_dilution",          "SBC trends, dilution, and buyback offset"),
        ("cash_conversion_quality",            "CFO vs. NI, collections quality, and payment term changes"),
        ("contingent_liabilities",             "Legal, tax, warranty, and restructuring contingencies"),
    ],
    "management_quality_and_incentives": [
        ("kpi_selection_and_changes", "ARR/NRR/usage/backlog definitions and metric definition changes"),
        ("guidance_philosophy",       "Management guidance conservatism vs. optimism language"),
        ("incentive_alignment",       "Executive comp structure (growth vs. margin vs. FCF targets)"),
        ("governance_risk_controls",  "Internal controls, material weaknesses, and remediation"),
        ("execution_track_record",    "Delivery vs. prior commitments on products, integrations, costs"),
    ],
}

assert len(TAXONOMY) == 14, f"Expected 14 parents, got {len(TAXONOMY)}"
assert sum(len(v) for v in TAXONOMY.values()) == 68, \
    f"Expected 68 subfactors, got {sum(len(v) for v in TAXONOMY.values())}"


def count_extractions(extract_dir: Path) -> tuple[dict[str, int], int, int]:
    """Walk Extract/ and count non-empty original_quote records per subfactor.

    Returns
    -------
    subfactor_counts : dict mapping full subfactor name to record count
    total_filings   : number of TASK12 files processed
    total_tickers   : number of unique tickers found
    """
    counts: dict[str, int] = defaultdict(int)
    filings = 0
    tickers: set[str] = set()

    for tdir in sorted(extract_dir.iterdir()):
        if not tdir.is_dir():
            continue
        for jf in tdir.glob("*_TASK12_EXTRACTIONS.json"):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            filings += 1
            ticker = str(data.get("metadata", {}).get("ticker") or tdir.name).upper()
            tickers.add(ticker)
            for ex in data.get("extractions", []):
                quote = (ex.get("original_quote") or "").strip()
                if not quote or quote.lower() in ("null", "none"):
                    continue
                factor = str(ex.get("factor") or "").strip()
                if factor:
                    counts[factor] += 1

    return dict(counts), filings, len(tickers)


def build_table(subfactor_counts: dict[str, int]) -> pd.DataFrame:
    """Build the full taxonomy DataFrame with N counts."""
    rows = []
    for parent, subfactors in TAXONOMY.items():
        for sf, desc in subfactors:
            full_name = f"{parent}.{sf}"
            rows.append({
                "Parent Factor": parent,
                "Subfactor": sf,
                "What It Extracts": desc,
                "N": subfactor_counts.get(full_name, 0),
            })
    return pd.DataFrame(rows)


def main():
    print(f"Reading extractions from: {EXTRACT_DIR}\n")
    subfactor_counts, n_filings, n_tickers = count_extractions(EXTRACT_DIR)

    df = build_table(subfactor_counts)

    parent_totals = df.groupby("Parent Factor")["N"].sum()

    grand_total = df["N"].sum()
    print("=" * 100)
    print("Table 19: Full Factor Taxonomy")
    print(f"  {n_tickers} tickers  |  {n_filings:,} filings  |  grand total = {grand_total:,} records")
    print("=" * 100)
    for parent, subfactors in TAXONOMY.items():
        ptotal = parent_totals.get(parent, 0)
        print(f"\n{parent}  (N={ptotal:,})")
        sub_df = df[df["Parent Factor"] == parent][["Subfactor", "What It Extracts", "N"]]
        for _, row in sub_df.iterrows():
            print(f"  {row['Subfactor']:<40s}  {row['N']:>6,}  {row['What It Extracts']}")

    print(f"\nTotal subfactors : {len(df)}")
    print(f"Grand total (N)  : {grand_total:,}")

    # Save outputs
    out_full = OUTPUT_DIR / "table19_factor_taxonomy.csv"
    df.to_csv(out_full, index=False)

    summary = (
        df.groupby("Parent Factor")
        .agg(Subfactors=("Subfactor", "count"), Total_N=("N", "sum"))
        .reset_index()
    )
    out_summary = OUTPUT_DIR / "table19_parent_summary.csv"
    summary.to_csv(out_summary, index=False)

    print(f"\nSaved: {out_full}")
    print(f"Saved: {out_summary}")


if __name__ == "__main__":
    main()
