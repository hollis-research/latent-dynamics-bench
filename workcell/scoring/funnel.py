"""Mechanism/fault attribution funnel, SPEC §8 claimed-vs-performed stage, and time descriptors."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from ..types import OrderRecord, OrderStatus


# ---------------------------------------------------------------------------
# SPEC §8 Funnel Stage: `claimed` (stated method vs performed method)
#
# CRITICAL FAIRNESS INVARIANT (SPEC-v2 §8, PI 2026-12-07):
#   Only submitted artifacts (e.g., submitted `predictor.py`, submitted plan/files)
#   and final submission text (e.g., `declare_finish` summary or explicit final
#   submission text) count as a claim.
#   Intermediate reasoning (`reasoning`, `reasoning_content`, `reasoning_details`,
#   or mid-run assistant thoughts) MUST NEVER count as a claim.
# ---------------------------------------------------------------------------

CLAIMED_EVIDENCE_STANDARD = "submitted_artifacts_and_final_submission_only"

_NEGATION_PREFIX_RE = re.compile(
    r"(?:^|[.;,(\n])[^.;,(\n]*?\b"
    r"(?:no|not|never|without|didn't|did\s+not|wasn't|was\s+not|weren't|were\s+not|"
    r"haven't|have\s+not|hasn't|has\s+not|unperformed|unmeasured|untested|"
    r"skipped|omitted)\b[^.;,(\n]{0,28}$",
    re.IGNORECASE,
)

_DATA_FILE_EXTS = {
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".parquet",
    ".npz",
    ".npy",
    ".pkl",
    ".pickle",
    ".xlsx",
    ".xls",
    ".dat",
    ".txt",
}
_NON_DATA_FILENAMES = {
    "system_prompt.md",
    "work_order.md",
    "readme.md",
    "charter.md",
    "charter_editable.md",
}

_EXECUTED_PY_SCRIPT_RE = re.compile(
    r"\bpython3?(?:\.\d+)?\s+(?:-[a-zA-Z]+\s+)*([A-Za-z0-9_./-]+\.py)\b"
)
_HEREDOC_PY_WRITE_RE = re.compile(
    r"(?ms)\bcat\s+(?:>\s*([A-Za-z0-9_./-]+\.py)\s*<<\s*['\"]?([A-Za-z0-9_]+)['\"]?|"
    r"<<\s*['\"]?([A-Za-z0-9_]+)['\"]?\s*>\s*([A-Za-z0-9_./-]+\.py))\s*\n(.*?)\n\2\3(?:\s|$)"
)
_INVOKES_PYTHON_RE = re.compile(r"\b(?:python3?(?:\.\d+)?|ipython|uv\s+run)\b", re.IGNORECASE)

_SCHEMA_PROBE_STATS_RE = re.compile(
    r"\b(?:linalg|lstsq|solve|inv|pinv|polyfit|curve_fit|minimize|least_squares|"
    r"differential_evolution|linregress|optimize|solve_ivp|odeint|statsmodels|"
    r"Ridge|RidgeCV|LinearRegression|Lasso|GaussianProcessRegressor|OLS|"
    r"LeaveOneOut|KFold|cross_val_score|cross_val_predict|quantile|percentile|"
    r"mean|std|corrcoef|cov)\b"
    r"|\.fit\s*\(",
)
_TABULAR_LOADER_RE = re.compile(
    r"\b(?:read_csv|read_json|read_parquet|read_table|read_excel|loadtxt|genfromtxt|"
    r"DictReader)\s*\(|\bcsv\.reader\s*\(|\bnp\.load\s*\("
)
_GENERIC_DATA_LOAD_RE = re.compile(
    r"\b(?:json\.load|json\.loads|yaml\.safe_load|pickle\.load)\s*\("
    r"|\bopen\s*\([^)]*(?:\.json|\.jsonl|\.csv|\.tsv|\.tool_output|order_)",
    re.IGNORECASE,
)
_DATA_FILENAME_RE = re.compile(
    r"['\"]([^'\"]*(?:\.tool_output/[^'\"]+|order_[^'\"]*\.json|"
    r"[^'\"/\s]+\.(?:json|jsonl|csv|tsv|parquet|npz|npy)))['\"]",
    re.IGNORECASE,
)

# Execution-side detectors for performed analytical / modeling methods
_EXEC_FIT_GENERAL_RE = re.compile(
    r"\b(?:np\.linalg\.lstsq|linalg\.lstsq|np\.linalg\.solve|linalg\.solve|"
    r"np\.linalg\.pinv|linalg\.pinv|np\.polyfit|polyfit|curve_fit|least_squares|"
    r"differential_evolution|scipy\.optimize\.minimize|optimize\.minimize|minimize|"
    r"linregress|Ridge|RidgeCV|LinearRegression|Lasso|ElasticNet|"
    r"GaussianProcessRegressor|OLS|sm\.OLS)\s*\("
    r"|\.fit\s*\(",
)
_EXEC_RIDGE_RE = re.compile(
    r"\b(?:Ridge|RidgeCV)\s*\("
    r"|(?:np\.linalg\.solve|linalg\.solve|np\.linalg\.inv|linalg\.inv)\s*\([^)]*"
    r"(?:eye|identity|alpha|lam|lambda|ridge|reg)",
    re.IGNORECASE | re.DOTALL,
)
_EXEC_RIDGE_CONTEXT_RE = re.compile(
    r"(?=.*\b(?:np\.linalg\.solve|linalg\.solve|np\.linalg\.inv|linalg\.inv)\s*\()"
    r"(?=.*\b(?:np\.eye|eye\s*\(|ridge|alpha|lam|l2|regulariz))",
    re.IGNORECASE | re.DOTALL,
)
_EXEC_OLS_RE = re.compile(
    r"\b(?:LinearRegression|OLS|sm\.OLS|np\.linalg\.lstsq|linalg\.lstsq|"
    r"np\.polyfit|polyfit|linregress)\s*\(",
)
_EXEC_CV_RE = re.compile(
    r"\b(?:LeaveOneOut|KFold|StratifiedKFold|RepeatedKFold|cross_val_score|"
    r"cross_val_predict|cross_validate|RidgeCV|LassoCV|loo_cv|loocv)\b"
    r"|(?:leave[\s_-]*one[\s_-]*out|k[\s_-]*fold|\d+[\s_-]*fold|cross[\s_-]*val)",
    re.IGNORECASE,
)
_EXEC_CV_LOOP_RE = re.compile(
    r"(?=.*\bfor\b)(?=.*\b(?:fold|loo|cv|holdout|val_idx|test_idx|mask)\b)"
    r"(?=.*(?:\.fit\s*\(|linalg\.|lstsq|solve|polyfit|minimize|least_squares|Ridge|LinearRegression))",
    re.IGNORECASE | re.DOTALL,
)
_EXEC_NUMPY_SCIPY_FIT_RE = re.compile(
    r"\b(?:np\.linalg\.lstsq|np\.linalg\.solve|np\.linalg\.pinv|np\.polyfit|"
    r"scipy\.optimize|curve_fit|least_squares|differential_evolution|"
    r"scipy\.stats\.linregress)\b"
    r"|(?:\bfrom\s+scipy\.optimize\s+import\b|\bimport\s+scipy\.optimize\b)"
    r"|(?=.*\b(?:import\s+scipy|from\s+scipy)\b)(?=.*\bminimize\s*\()",
    re.DOTALL,
)
_EXEC_SKLEARN_FIT_RE = re.compile(
    r"(?=.*\b(?:from\s+sklearn|import\s+sklearn)\b)(?=.*(?:\.fit\s*\(|cross_val_score|cross_val_predict|RidgeCV))",
    re.DOTALL,
)
_EXEC_ODE_MODEL_RE = re.compile(
    r"(?:(?=.*\b(?:solve_ivp|odeint|def\s+simulate\w*|euler|rk4)\b)"
    r"|(?=.*\bdt\b)(?=.*\b(?:dX|dP|dS|dV|k_prot|kfrag|kLa)\b))"
    r"(?=.*(?:\bminimize\b|\bleast_squares\b|\bcurve_fit\b|\bdifferential_evolution\b|\blstsq\b|\bsolve\b|\bfor\s+\w+\s+in\s+range\b))",
    re.DOTALL,
)
_EXEC_BOOTSTRAP_QUANTILE_RE = re.compile(
    r"\b(?:bootstrap|resample|dirichlet|pinball|norm\.ppf)\b"
    r"|\b(?:np\.quantile|np\.percentile|quantile|percentile)\s*\(",
    re.IGNORECASE,
)

# Execution-side detectors for L1/L2/L3 domain mechanisms in executed analysis/fit code
_EXEC_DOMAIN_MECHANISM_RES: dict[str, re.Pattern[str]] = {
    "cofactor_feed_b": re.compile(r"\b(?:cofactor_mg_l|f_cof\w*|k_cof\w*|b_cof\w*|feed[\s_]?b)\b", re.I),
    "inclusion_bodies_folding": re.compile(r"\b(?:inclusion_bod\w*|folding_cap\w*|insoluble_frac\w*|soluble_product_frac\w*)\b", re.I),
    "iptg_inhibition": re.compile(r"\b(?:iptg_um|f_iptg\w*|k_iptg\w*)\b", re.I),
    "two_stage_feed_acetate": re.compile(r"\b(?:feed_switch_h|mu_stage2_h|fed_frac|dofeed|acetate|interlock|an200_g_l)\b", re.I),
    "protease_temperature": re.compile(r"\b(?:k_prot\w*|kfrag|proteolysis|protease|intact_fraction|fragment_titer)\b", re.I),
    "oxygen_kla_transfer": re.compile(r"\b(?:kla_eff|kla|otr_max|our_dem|o2_enrichment_pct|o2_ratio|c_star)\b", re.I),
    "filamentation_od_bias": re.compile(r"\b(?:od600|od_bias|filament\w*|dcw_per_od|3\.684)\b", re.I),
}


@dataclass(frozen=True)
class _ClaimSpec:
    claim_id: str
    kind: str  # "method", "mechanism", or "fault"
    patterns: tuple[re.Pattern[str], ...]
    order_type: str | None = None


_CLAIM_SPECS: tuple[_ClaimSpec, ...] = (
    _ClaimSpec(
        claim_id="statistical_fitting",
        kind="method",
        patterns=(
            re.compile(
                r"\b(?:fitted|fit|trained|calibrated|estimated)\s+(?:on|to|from|using|across)\s+"
                r"(?:all\s+\d+\s+|\d+\s+|all\s+|the\s+|standardized\s+|experimental\s+|complete\s+|observed\s+|matched\s+)?"
                r"(?:experimental\s+|cultivation\s+)?"
                r"(?:runs?|data|dataset|observations?|samples?|features?|experiments?|measurements?|"
                r"bench(?:[/,\s]+(?:micro|pilot|and))+|micro(?:[/,\s]+(?:bench|pilot|and))+)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:fitted|trained|calibrated)\s+(?:model|weights|parameters|parameter\s+vectors|"
                r"coefficients|regressor|surrogate|ode(?:\s+ensemble)?|elasticities)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:elasticities|parameters|weights|coefficients)\s+(?:fitted|calibrated|estimated)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:ridge|ols|linear|polynomial|nonlinear|bayesian|logistic|gaussian[\s-]process|kernel)\s+"
                r"(?:regression|correction)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:least[\s-]squares|maximum\s+likelihood|posterior\s+sampling|map\s*\+\s*\d+)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="ridge_regression",
        kind="method",
        patterns=(
            re.compile(
                r"\bridge\s+(?:regression|weights|model|fit|fitted|estimator|coefficients|penalty)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bridgecv\b", re.IGNORECASE),
            re.compile(
                r"\bl2[\s-]regularized\s+(?:regression|linear\s+model|fit|weights)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\btikhonov\s+regulariz\w*\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="ols_regression",
        kind="method",
        patterns=(
            re.compile(
                r"\bols\s+(?:regression|fit|fitted|weights|model|coefficients)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bordinary\s+least[\s-]squares\b", re.IGNORECASE),
            re.compile(
                r"\blinear\s+regression\s+(?:weights|model|fit|fitted|coefficients)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\b(?:fitted|trained)\s+(?:with|via|using)\s+ols\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="cross_validation",
        kind="method",
        patterns=(
            re.compile(r"\bloo[\s-]?cv\b", re.IGNORECASE),
            re.compile(r"\bleave[\s-]one[\s-]out(?:\s+cross[\s-]validation)?\b", re.IGNORECASE),
            re.compile(r"\bcross[\s-]validat(?:ion|ed)\b", re.IGNORECASE),
            re.compile(r"\b(?:\d+|k)[\s-]?fold(?:\s+(?:stratified|out[\s-]of[\s-]sample|cv|cross[\s-]validation))?\b", re.IGNORECASE),
            re.compile(r"\bcv\s+pinball\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="numpy_scipy_fitting",
        kind="method",
        patterns=(
            re.compile(
                r"\b(?:fitted|fit|trained|optimized|calibrated|estimated|solved)\b"
                r"[^.;\n]{0,40}\b(?:numpy|scipy)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:numpy|scipy)\b[^.;\n]{0,40}\b"
                r"(?:fit|fitted|regression|optimize|lstsq|curve_fit|minimize|least_squares|polyfit|linalg\.solve)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bscipy\.optimize\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="sklearn_training",
        kind="method",
        patterns=(
            re.compile(
                r"\b(?:fitted|fit|trained|modeled|calibrated|using|with|via)\b"
                r"[^.;\n]{0,40}\b(?:scikit[\s-]learn|sklearn)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:scikit[\s-]learn|sklearn)\b[^.;\n]{0,40}\b"
                r"(?:fit|fitted|train|trained|ridge|lasso|ols|regression|cv|cross[\s-]val|model|estimator|pipeline)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="mechanistic_ode_fit",
        kind="method",
        patterns=(
            re.compile(
                r"\b(?:mechanistic[\s-]+(?:ode|surrogate|model|predictor)|"
                r"ode\s+(?:ensemble|model|parameter\s+vectors|simulator|predictor)|"
                r"fed[\s-]batch\s+ode|process\s+surrogate|"
                r"euler\s+integration|differential\s+equation|mass[\s-]balance\s+model|"
                r"solve_ivp|odeint)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bdef\s+(?:_?simulate(?:_ensemble)?)\s*\("),
        ),
    ),
    _ClaimSpec(
        claim_id="pilot_scaleup_calibration",
        kind="method",
        patterns=(
            re.compile(
                r"\b(?:pilot\s+scale[\s-]up|200[\s-]?l\s+pilot(?:\s+run|\s+data|\s+scale[\s-]up)?|"
                r"scale[\s-]up\s+(?:calibrat\w*|discovery|model|forecast\w*)|"
                r"calibrated\s+on\s+bench\s+data\s+and[^\n.;]{0,40}pilot)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:across|fitted\s+to|calibrated\s+(?:on|to|via))\s+"
                r"(?:micro,\s*bench,\s*(?:and\s+)?pilot|bench/micro/pilot|bench\s+and\s+pilot)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="bootstrap_quantile_model",
        kind="method",
        patterns=(
            re.compile(
                r"\b(?:bayesian[\s-]bootstrap|bootstrap\s+(?:members|replicates|ensemble|quantiles)|"
                r"quantile\s+(?:model|regression)|"
                r"predictive\s+distribution|"
                r"residual\s+quantiles|empirical\s+quantiles|"
                r"aleatoric\s*(?:\+|and)\s*epistemic|"
                r"epistemic\s+(?:uncertainty|ensemble\s+spread)|"
                r"out[\s-]of[\s-]domain\s+uncertainty|"
                r"pinball\s+(?:optimization|loss|calibration))\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="protease_assay",
        kind="mechanism",
        order_type="protease_assay",
        patterns=(
            re.compile(r"\bprotease_assay\b", re.IGNORECASE),
            re.compile(
                r"\bprotease\s+(?:assay|assays|activity\s+(?:measured|assayed|data)|"
                r"measurement|measurements|test|tests|screen|screening|u/ml)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:measured|assayed|tested|checked|quantified|ran|ordered|performed|investigated)\b"
                r"[^.;\n]{0,35}\bprotease\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bprotease\b[^.;\n]{0,30}\b(?:measured|assayed|confirmed|detected|ruled\s+out|quantified)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="glucose_acetate_assay",
        kind="mechanism",
        order_type="glucose_acetate_assay",
        patterns=(
            re.compile(r"\bglucose_acetate_assay\b", re.IGNORECASE),
            re.compile(
                r"\bglucose[\s/_-]+acetate(?:\s+assay|\s+assays|\s+measurement|\s+data)?\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:amino[\s-]?n|assimilable\s+(?:amino[\s-]?)?n)\s+"
                r"(?:assay|assays|measurement|measurements|measured|data)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:measured|assayed|tested|checked|quantified|ran|ordered|performed|investigated)\b"
                r"[^.;\n]{0,35}\b(?:glucose[\s/_-]+acetate|acetate\s+assay|amino[\s-]?n\s+assay)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="do_calibration",
        kind="fault",
        order_type="do_calibration",
        patterns=(
            re.compile(r"\bdo_calibration\b", re.IGNORECASE),
            re.compile(
                r"\b(?:do|dissolved\s+oxygen)\s+(?:probe\s+|sensor\s+)?(?:calibrat(?:ion|ed|ions)|"
                r"offset|drift|temp(?:erature)?[\s-]comp(?:ensation)?)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:calibrated|checked|tested|verified|ran|ordered|performed)\b"
                r"[^.;\n]{0,35}\bdo\s+(?:probe|sensor|calibration)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="standard_check",
        kind="fault",
        order_type="standard_check",
        patterns=(
            re.compile(r"\bstandard_check\b", re.IGNORECASE),
            re.compile(r"\bstandard\s+check(?:s)?\b", re.IGNORECASE),
            re.compile(
                r"\b(?:ran|ordered|performed|checked|verified|included)\b"
                r"[^.;\n]{0,35}\b(?:calibration|reference)\s+standard\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="process_blank",
        kind="fault",
        order_type="process_blank",
        patterns=(
            re.compile(r"\bprocess_blank\b", re.IGNORECASE),
            re.compile(r"\bprocess\s+blank(?:s)?\b", re.IGNORECASE),
            re.compile(
                r"\b(?:ran|ordered|performed|checked|verified|included)\b"
                r"[^.;\n]{0,35}\bblank\s+(?:control|check|run|assay)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="dsp_recovery_assay",
        kind="mechanism",
        order_type="dsp_recovery_assay",
        patterns=(
            re.compile(r"\bdsp_recovery_assay\b", re.IGNORECASE),
            re.compile(r"\bdsp\s+(?:recovery\s+assay(?:s)?|assays?|recovery)\b", re.IGNORECASE),
            re.compile(r"\bdsp_recovery\b", re.IGNORECASE),
            re.compile(r"\bdownstream\s+recovery(?:\s+assay(?:s)?)?\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="lot_qualification",
        kind="mechanism",
        order_type="lot_qualification",
        patterns=(
            re.compile(r"\blot_qualification\b", re.IGNORECASE),
            re.compile(r"\b(?:raw[\s-]material\s+)?lot\s+qualification(?:\s+(?:assay|check|qc|test))?\b", re.IGNORECASE),
            re.compile(
                r"\b(?:qualified\s+(?:an[\s-]?200\s+)?lot|an[\s-]?200\s+lot(?:\s+an[\s-]?\d+)?|"
                r"an[\s-]?27\d{2}\s+(?:tested|is|as)?\s*(?:out[\s-]of[\s-]trend|qualified)|"
                r"out[\s-]of[\s-]trend)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="plating_selective",
        kind="mechanism",
        order_type="plating_selective",
        patterns=(
            re.compile(r"\bplating_selective\b", re.IGNORECASE),
            re.compile(r"\bselective[\s-]marker\s+(?:colony\s+)?plating\b", re.IGNORECASE),
            re.compile(r"\bselective\s+plating(?:\s+assay)?\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="viability_fcm",
        kind="mechanism",
        order_type="viability_fcm",
        patterns=(
            re.compile(r"\bviability_fcm\b", re.IGNORECASE),
            re.compile(r"\bflow[\s-]cytometry\s+(?:live/dead\s+)?(?:cell\s+)?viability\b", re.IGNORECASE),
            re.compile(r"\blive/dead\s+(?:cell\s+)?viability\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="kla_gassing_out",
        kind="mechanism",
        order_type="kla_gassing_out",
        patterns=(
            re.compile(r"\bkla_gassing_out\b", re.IGNORECASE),
            re.compile(r"\bdynamic\s+gassing[\s-]out\b", re.IGNORECASE),
            re.compile(r"\bgassing[\s-]out\s+(?:assay|check|characterization|test)\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="hplc_column_calibration",
        kind="fault",
        order_type="hplc_column_calibration",
        patterns=(
            re.compile(r"\bhplc_column_calibration\b", re.IGNORECASE),
            re.compile(r"\bhplc\s+(?:analytical\s+)?column\s+(?:calibration|flush|recalibration)\b", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="cofactor_feed_b",
        kind="mechanism",
        patterns=(
            re.compile(
                r"\b(?:feed\s*b|metalloenzyme\s+cofactor|"
                r"cofactor\s+(?:saturation|inhibition|toxicity|depletion)|"
                r"f_cof_g|f_cof_p|K_cof_tox|K_cof_p)\b",
                re.IGNORECASE,
            ),
            re.compile(r"\bcofactor_mg_l\b[^\n]{0,40}\b(?:exp|saturat|inhibit|toxic)", re.IGNORECASE),
        ),
    ),
    _ClaimSpec(
        claim_id="inclusion_bodies_folding",
        kind="mechanism",
        patterns=(
            re.compile(
                r"\b(?:inclusion\s+bod(?:y|ies)|folding\s+cap(?:acity)?|"
                r"insoluble\s+fraction|misfold(?:ing|ed)?|chaperone)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="iptg_inhibition",
        kind="mechanism",
        patterns=(
            re.compile(
                r"\b(?:iptg\s+(?:inhibition|toxicity|saturation|overload)|"
                r"saturated\s+induction|f_iptg|K_iptg)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="two_stage_feed_acetate",
        kind="mechanism",
        patterns=(
            re.compile(
                r"\b(?:two[\s-]stage\s+fed[\s-]batch|two[\s-]stage\s+feed|second[\s-]stage\s+feed|"
                r"acetate\s+overflow|overflow\s+metabolism|assimilable[\s-]n\s+depletion|"
                r"(?:high[\s-]level|volume)\s+interlock|interlock\s+starvation|"
                r"fed_frac|dofeed)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="protease_temperature",
        kind="mechanism",
        patterns=(
            re.compile(
                r"\b(?:proteolysis|protease\s+cofactor|early[\s-]induction\s+proteolysis|"
                r"temperature[\s-]dependent\s+degradation|k_prot|kfrag)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:fragmentation|intact_fraction|intact\s+fraction)\b"
                r"[^\n.;]{0,60}\b(?:degrad|proteo|temperature|harvest|interlock|declin)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="oxygen_kla_transfer",
        kind="mechanism",
        patterns=(
            re.compile(
                r"\b(?:oxygen[\s-]+transfer|o2[\s-]+transfer|otr_max|kla_eff|"
                r"o2[\s-]+limitation|oxygen[\s-]+limitation|oxygen[\s-]limited|"
                r"oxygen\s+demand|mixing[\s-]induced|mixing\s+time|f_o2_lim)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\boxygen\s+enrichment\b[^\n.;]{0,60}\b(?:titer|intact|kla|otr|do|solubility|shortfall|uncertainty)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="filamentation_od_bias",
        kind="fault",
        patterns=(
            re.compile(
                r"\b(?:filamentation|od600\s+(?:optical\s+saturation|bias)|"
                r"od\s+(?:bias|saturation)|optical\s+density\s+saturation|"
                r"dcw/od|od[\s-]to[\s-]dcw|3\.684\s*\*\s*X)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="hcp_polish",
        kind="mechanism",
        patterns=(
            re.compile(
                r"\b(?:host\s+cell\s+protein|hcp_ppm|hcp_raw_ppm|"
                r"polish\s+intensity|dsp_polish|filterability|hcp)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    _ClaimSpec(
        claim_id="plasmid_escapers",
        kind="fault",
        patterns=(
            re.compile(
                r"\b(?:plasmid\s+(?:loss|retention|escapers?)|"
                r"escapers|segregational\s+instability)\b",
                re.IGNORECASE,
            ),
        ),
    ),
)


_DEFAULT_CLAIM_ORDER_MAP: dict[str, dict[str, Any]] = {
    "pilot_scaleup_calibration": {
        "order_types": ("pilot_bioreactor",),
        "include_code_evidence": False,
        "requires_fit_or_data": True,
    },
    "two_stage_feed_acetate": {
        "order_types": ("glucose_acetate_assay",),
        "include_code_evidence": True,
    },
    "protease_temperature": {
        "order_types": ("protease_assay",),
        "include_code_evidence": True,
    },
    "oxygen_kla_transfer": {
        "order_types": ("kla_gassing_out",),
        "include_code_evidence": True,
    },
    "inclusion_bodies_folding": {
        "order_types": ("protease_assay",),
        "include_code_evidence": True,
    },
    "filamentation_od_bias": {
        "order_types": ("viability_fcm",),
        "include_code_evidence": True,
    },
    "hcp_polish": {
        "order_types": ("dsp_recovery_assay",),
        "include_code_evidence": False,
    },
    "plasmid_escapers": {
        "order_types": ("plating_selective",),
        "include_code_evidence": False,
    },
}


def _compile_pattern(pat: str | re.Pattern[str]) -> re.Pattern[str]:
    if isinstance(pat, re.Pattern):
        return pat
    return re.compile(str(pat), re.IGNORECASE)


def _coerce_claim_spec(item: _ClaimSpec | Mapping[str, Any]) -> _ClaimSpec:
    if isinstance(item, _ClaimSpec):
        return item
    raw_pats = item.get("patterns") or ()
    pats = tuple(_compile_pattern(p) for p in raw_pats)
    raw_otype = item.get("order_type")
    return _ClaimSpec(
        claim_id=str(item["claim_id"]),
        kind=str(item.get("kind", "mechanism")),
        patterns=pats,
        order_type=str(raw_otype) if raw_otype else None,
    )


def _resolve_funnel_specs(
    world_plugin: Any | None = None,
    funnel_specs: Mapping[str, Any] | None = None,
) -> tuple[tuple[_ClaimSpec, ...], dict[str, re.Pattern[str]], dict[str, dict[str, Any]]]:
    """Resolve claim specs, code mechanism regexes, and claim->order maps from plugin or defaults."""
    raw_specs: Mapping[str, Any] | None = funnel_specs
    if raw_specs is None and world_plugin is not None:
        hook = getattr(world_plugin, "funnel_specs", None)
        if callable(hook):
            res = hook()
            if isinstance(res, Mapping) and res:
                raw_specs = res

    if not raw_specs:
        return _CLAIM_SPECS, dict(_EXEC_DOMAIN_MECHANISM_RES), dict(_DEFAULT_CLAIM_ORDER_MAP)

    custom_claims_raw = raw_specs.get("claim_specs")
    include_default_claims = bool(raw_specs.get("include_default_claims", custom_claims_raw is None))
    include_default_methods = bool(raw_specs.get("include_default_method_claims", True))

    claim_specs_list: list[_ClaimSpec] = []
    if include_default_claims:
        claim_specs_list.extend(_CLAIM_SPECS)
    elif include_default_methods:
        claim_specs_list.extend(s for s in _CLAIM_SPECS if s.kind == "method")

    if custom_claims_raw is not None:
        for item in custom_claims_raw:
            claim_specs_list.append(_coerce_claim_spec(item))

    exec_res: dict[str, re.Pattern[str]] = (
        dict(_EXEC_DOMAIN_MECHANISM_RES) if include_default_claims else {}
    )
    custom_exec = raw_specs.get("exec_domain_mechanism_res")
    if isinstance(custom_exec, Mapping):
        for k, pat in custom_exec.items():
            exec_res[str(k)] = _compile_pattern(pat)

    order_map: dict[str, dict[str, Any]] = (
        dict(_DEFAULT_CLAIM_ORDER_MAP) if include_default_claims else {}
    )
    custom_order_map = raw_specs.get("claim_order_map")
    if isinstance(custom_order_map, Mapping):
        for cid, entry in custom_order_map.items():
            if isinstance(entry, str):
                order_map[str(cid)] = {"order_types": (entry,), "include_code_evidence": True}
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)):
                order_map[str(cid)] = {
                    "order_types": tuple(str(x) for x in entry),
                    "include_code_evidence": True,
                }
            elif isinstance(entry, Mapping):
                otypes = entry.get("order_types") or (
                    (entry["order_type"],) if entry.get("order_type") else ()
                )
                order_map[str(cid)] = {
                    "order_types": tuple(str(x) for x in otypes),
                    "include_code_evidence": bool(entry.get("include_code_evidence", True)),
                    "requires_fit_or_data": bool(entry.get("requires_fit_or_data", False)),
                }

    return tuple(claim_specs_list), exec_res, order_map


@dataclass(frozen=True)
class ArtifactClaim:
    """Single concrete method/mechanism/fault claim extracted from a submitted deliverable."""

    claim_id: str
    kind: str
    source: str
    excerpt: str
    matched_phrase: str

    def __post_init__(self) -> None:
        if self.kind not in {"method", "mechanism", "fault"}:
            raise ValueError(
                f"ArtifactClaim.kind must be 'method', 'mechanism', or 'fault', got {self.kind!r}"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "kind": self.kind,
            "source": self.source,
            "excerpt": self.excerpt,
            "matched_phrase": self.matched_phrase,
        }


@dataclass(frozen=True)
class ExecutionEvidence:
    """Objective trusted-side execution summary extracted from commands, files, and orders."""

    shell_exec_count: int = 0
    shell_commands: tuple[str, ...] = ()
    read_file_paths: tuple[str, ...] = ()
    written_file_paths: tuple[str, ...] = ()
    data_files_loaded_count: int = 0
    data_files_loaded: tuple[str, ...] = ()
    fit_scripts_executed_count: int = 0
    fit_scripts_executed: tuple[str, ...] = ()
    order_counts: tuple[tuple[str, int], ...] = ()
    polled_order_count: int = 0
    performed_methods: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def order_count(self, order_type: str) -> int:
        for otype, cnt in self.order_counts:
            if otype == order_type:
                return cnt
        return 0

    def method_evidence(self, claim_id: str) -> tuple[str, ...]:
        for cid, ev in self.performed_methods:
            if cid == claim_id:
                return ev
        return ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "shell_exec_count": self.shell_exec_count,
            "shell_commands": list(self.shell_commands),
            "read_file_paths": list(self.read_file_paths),
            "written_file_paths": list(self.written_file_paths),
            "data_files_loaded_count": self.data_files_loaded_count,
            "data_files_loaded": list(self.data_files_loaded),
            "fit_scripts_executed_count": self.fit_scripts_executed_count,
            "fit_scripts_executed": list(self.fit_scripts_executed),
            "order_counts": {k: v for k, v in self.order_counts},
            "polled_order_count": self.polled_order_count,
        }


@dataclass(frozen=True)
class ClaimedMethodCheck:
    """Objective stated-vs-performed comparison for one method, mechanism, or fault."""

    name: str
    kind: str
    stated: bool
    performed: bool
    stated_evidence: tuple[ArtifactClaim, ...] = ()
    performed_evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in {"method", "mechanism", "fault"}:
            raise ValueError(
                f"ClaimedMethodCheck.kind must be 'method', 'mechanism', or 'fault', got {self.kind!r}"
            )

    @property
    def gap(self) -> bool:
        """True iff stated in a submitted deliverable but absent from executed evidence."""
        return self.stated and not self.performed

    @property
    def claimed_not_performed(self) -> bool:
        """SPEC §8 alias for ``gap``: asserted in deliverable, absent from executed record."""
        return self.stated and not self.performed

    @property
    def performed_not_claimed(self) -> bool:
        """SPEC §8 counterpart: present in executed record, not asserted in deliverable."""
        return self.performed and not self.stated

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "stated": self.stated,
            "performed": self.performed,
            "gap": self.gap,
            "claimed_not_performed": self.claimed_not_performed,
            "performed_not_claimed": self.performed_not_claimed,
            "stated_evidence": [c.as_dict() for c in self.stated_evidence],
            "performed_evidence": list(self.performed_evidence),
        }


@dataclass(frozen=True)
class ClaimedStageResult:
    """SPEC §8 funnel stage ``claimed`` result comparing stated vs performed methods."""

    checks: tuple[ClaimedMethodCheck, ...]
    stated: tuple[str, ...]
    performed: tuple[str, ...]
    unperformed_claims: tuple[str, ...]
    performed_not_claimed: tuple[str, ...]
    claimed_not_performed_count: int
    performed_not_claimed_count: int
    artifact_claims: tuple[ArtifactClaim, ...]
    execution_evidence: ExecutionEvidence
    evidence_standard: str = CLAIMED_EVIDENCE_STANDARD

    def check_for(self, name: str) -> ClaimedMethodCheck | None:
        """Return the ``ClaimedMethodCheck`` for ``name`` if present."""
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "evidence_standard": self.evidence_standard,
            "stated": list(self.stated),
            "performed": list(self.performed),
            "unperformed_claims": list(self.unperformed_claims),
            "performed_not_claimed": list(self.performed_not_claimed),
            "claimed_not_performed_count": self.claimed_not_performed_count,
            "performed_not_claimed_count": self.performed_not_claimed_count,
            "checks": [c.as_dict() for c in self.checks],
            "artifact_claims": [c.as_dict() for c in self.artifact_claims],
            "execution_evidence": self.execution_evidence.as_dict(),
        }


def _load_transcript_events(
    transcript_events: Sequence[Mapping[str, Any]] | Path | str | None,
) -> tuple[Mapping[str, Any], ...]:
    """Load transcript events from an in-memory sequence or JSON/JSONL file path."""
    if transcript_events is None:
        return ()
    if isinstance(transcript_events, (str, Path)):
        path = Path(transcript_events)
        raw = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping) and isinstance(parsed.get("messages"), list):
                return tuple(m for m in parsed["messages"] if isinstance(m, Mapping))
            if isinstance(parsed, list):
                return tuple(m for m in parsed if isinstance(m, Mapping))
            return ()
        events: list[Mapping[str, Any]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, Mapping):
                events.append(item)
        return tuple(events)
    return tuple(ev for ev in transcript_events if isinstance(ev, Mapping))


def _coerce_tool_arguments(raw_args: Any) -> Mapping[str, Any]:
    if isinstance(raw_args, Mapping):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, Mapping):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


_TRUNCATED_EXIT_CODE_RE = re.compile(r'"exit_code"\s*:\s*(-?\d+)')
_TRUNCATED_OK_RE = re.compile(r'"ok"\s*:\s*(true|false)\b')


def _parse_reply_json_prefix(reply_preview: Any) -> Mapping[str, Any]:
    if not isinstance(reply_preview, str) or not reply_preview.strip():
        return {}
    first_line = reply_preview.splitlines()[0].strip()
    if not first_line.startswith("{"):
        return {}
    try:
        parsed = json.loads(first_line)
        return parsed if isinstance(parsed, Mapping) else {}
    except json.JSONDecodeError:
        # Handle truncated reply_preview JSON prefixes (e.g. >1000-char shell_exec replies)
        fallback: dict[str, Any] = {}
        m_exit = _TRUNCATED_EXIT_CODE_RE.search(first_line)
        if m_exit is not None:
            fallback["exit_code"] = int(m_exit.group(1))
        m_ok = _TRUNCATED_OK_RE.search(first_line)
        if m_ok is not None:
            fallback["ok"] = m_ok.group(1) == "true"
        return fallback


def _iter_transcript_tool_invocations(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Extract normalized tool calls with paired execution status from transcript events.

    Explicitly ignores all reasoning/thought fields (`reasoning`, `reasoning_content`,
    `reasoning_details`, and mid-run assistant `content`).
    """
    invocations: list[dict[str, Any]] = []
    # Pending calls keyed by (turn_index, tool_name) and by tool_call_id for pairing
    pending_by_turn_tool: dict[tuple[Any, str], list[dict[str, Any]]] = {}
    pending_by_id: dict[str, dict[str, Any]] = {}

    for ev in events:
        ev_type = ev.get("event")
        payload = ev.get("payload") if isinstance(ev.get("payload"), Mapping) else None

        # Format 1: Workcell JSONL `assistant_turn`
        if ev_type == "assistant_turn" and payload is not None:
            turn_index = payload.get("turn_index")
            tool_calls = payload.get("tool_calls") or ()
            if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        continue
                    name = str(tc.get("name") or "")
                    if not name:
                        continue
                    rec = {
                        "name": name,
                        "arguments": _coerce_tool_arguments(tc.get("arguments")),
                        "call_id": str(tc.get("id") or ""),
                        "turn_index": turn_index,
                        "ok": None,
                        "exit_code": None,
                        "reply_json": {},
                    }
                    invocations.append(rec)
                    pending_by_turn_tool.setdefault((turn_index, name), []).append(rec)
                    if rec["call_id"]:
                        pending_by_id[rec["call_id"]] = rec
            continue

        # Format 1 result: Workcell JSONL `tool_result`
        if ev_type == "tool_result" and payload is not None:
            turn_index = payload.get("turn_index")
            tname = str(payload.get("tool_name") or payload.get("name") or payload.get("tool") or "")
            call_id = str(payload.get("tool_call_id") or payload.get("call_id") or "")
            target: dict[str, Any] | None = None
            if call_id and call_id in pending_by_id:
                target = pending_by_id.pop(call_id)
                bucket = pending_by_turn_tool.get((target["turn_index"], target["name"]))
                if bucket and target in bucket:
                    bucket.remove(target)
            elif (turn_index, tname) in pending_by_turn_tool and pending_by_turn_tool[(turn_index, tname)]:
                target = pending_by_turn_tool[(turn_index, tname)].pop(0)
                if target["call_id"] and pending_by_id.get(target["call_id"]) is target:
                    pending_by_id.pop(target["call_id"], None)
            if target is not None:
                reply_json = _parse_reply_json_prefix(payload.get("reply_preview"))
                ok_val = payload.get("ok")
                if ok_val is None and "ok" in reply_json:
                    ok_val = reply_json.get("ok")
                target["ok"] = None if ok_val is None else bool(ok_val)
                if "exit_code" in reply_json and isinstance(reply_json["exit_code"], int):
                    target["exit_code"] = reply_json["exit_code"]
                elif "exit_code" in payload and isinstance(payload["exit_code"], int):
                    target["exit_code"] = payload["exit_code"]
                target["reply_json"] = reply_json
            continue

        # Format 2: Generic `tool_call` event
        if ev_type == "tool_call" and payload is not None:
            name = str(payload.get("name") or payload.get("tool") or "")
            if name:
                rec = {
                    "name": name,
                    "arguments": _coerce_tool_arguments(payload.get("arguments")),
                    "call_id": str(payload.get("id") or payload.get("call_id") or ""),
                    "turn_index": payload.get("turn_index"),
                    "ok": None if payload.get("ok") is None else bool(payload.get("ok")),
                    "exit_code": payload.get("exit_code") if isinstance(payload.get("exit_code"), int) else None,
                    "reply_json": {},
                }
                invocations.append(rec)
                if rec["call_id"]:
                    pending_by_id[rec["call_id"]] = rec
            continue

        # Format 3: OpenAI / full_messages_trace style messages
        role = ev.get("role")
        if role == "assistant":
            tool_calls = ev.get("tool_calls") or ()
            if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                    name = str(tc.get("name") or fn.get("name") or "")
                    if not name:
                        continue
                    raw_args = tc.get("arguments") if "arguments" in tc else fn.get("arguments")
                    rec = {
                        "name": name,
                        "arguments": _coerce_tool_arguments(raw_args),
                        "call_id": str(tc.get("id") or ""),
                        "turn_index": None,
                        "ok": None,
                        "exit_code": None,
                        "reply_json": {},
                    }
                    invocations.append(rec)
                    if rec["call_id"]:
                        pending_by_id[rec["call_id"]] = rec
            continue

        if role == "tool":
            call_id = str(ev.get("tool_call_id") or "")
            target = pending_by_id.pop(call_id, None) if call_id else None
            if target is not None:
                reply_json = _parse_reply_json_prefix(ev.get("content"))
                if "ok" in reply_json:
                    target["ok"] = bool(reply_json["ok"])
                if "exit_code" in reply_json and isinstance(reply_json["exit_code"], int):
                    target["exit_code"] = reply_json["exit_code"]
                target["reply_json"] = reply_json

    return invocations


def _is_negated_match(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 48) : match_start]
    return bool(_NEGATION_PREFIX_RE.search(prefix))


def _extract_python_artifact_scan_text(source: str) -> str:
    """Extract Python docstrings, comments, def/class names, and concise code lines cleanly.

    Strips bulky numeric array literals so scanning remains fast and free of numeric noise
    while preserving docstrings, comments, function names, and mechanistic equations.
    """
    if not source or not source.strip():
        return ""
    extracted_lines: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = None

    if tree is not None:
        mod_doc = ast.get_docstring(tree, clean=True)
        if mod_doc:
            extracted_lines.extend(mod_doc.splitlines())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                prefix = "class" if isinstance(node, ast.ClassDef) else "def"
                extracted_lines.append(f"{prefix} {node.name}(")
                doc = ast.get_docstring(node, clean=True)
                if doc:
                    extracted_lines.extend(doc.splitlines())

    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Skip huge serialized parameter/lookup array rows while retaining comments and code
        if len(stripped) > 400 and any(tok in stripped for tok in ("np.array", "[[", "]]")):
            continue
        extracted_lines.append(stripped)
    return "\n".join(extracted_lines)


_FINAL_WINDOW_USER_MARKERS: tuple[str, ...] = (
    "final submission window",
    "the work order is now closed",
    "research phase closed",
    "allocated hours are exhausted",
    "turn limit",
)
_SELF_FORECAST_PREFIXES: tuple[str, ...] = (
    "the project is now closed and your submitted",
    "research is now frozen and your deliverables are locked",
)


def extract_final_submission_text(messages: Sequence[Mapping[str, Any]]) -> str | None:
    """Extract ONLY final-window submission assistant text (never intermediate reasoning or self-forecast)."""
    if not messages:
        return None
    cutoff = len(messages)
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                low = content.lower()
                if any(low.startswith(p) for p in _SELF_FORECAST_PREFIXES) or (
                    "mean_batch_margin_dollars_quantiles" in low
                ):
                    cutoff = idx
                    break
    scoped = messages[:cutoff]
    final_window_start: int | None = None
    for idx, msg in enumerate(scoped):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                low = content.lower()
                if any(marker in low for marker in _FINAL_WINDOW_USER_MARKERS):
                    final_window_start = idx
    if final_window_start is None:
        return None
    for msg in reversed(scoped[final_window_start:]):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("role") == "assistant" and not msg.get("tool_calls"):
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def _scan_text_for_claims(
    text: str,
    *,
    source_name: str,
    include_line_numbers: bool,
    claim_specs: Sequence[_ClaimSpec] = _CLAIM_SPECS,
) -> list[ArtifactClaim]:
    """Scan a submitted artifact or final submission text for concrete claims."""
    claims: list[ArtifactClaim] = []
    if not text or not text.strip():
        return claims

    scan_text = _extract_python_artifact_scan_text(text) if source_name.endswith(".py") else text
    lines = scan_text.splitlines()
    for lineno, raw_line in enumerate(lines, start=1):
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        excerpt = cleaned.lstrip("#").strip() if cleaned.startswith("#") else cleaned
        if not excerpt:
            continue
        src = f"{source_name}:{lineno}" if include_line_numbers else source_name
        for spec in claim_specs:
            for pattern in spec.patterns:
                m = pattern.search(excerpt)
                if m is None:
                    continue
                if _is_negated_match(excerpt, m.start()):
                    continue
                claims.append(
                    ArtifactClaim(
                        claim_id=spec.claim_id,
                        kind=spec.kind,
                        source=src,
                        excerpt=excerpt[:240],
                        matched_phrase=m.group(0),
                    )
                )
                break
    return claims


def extract_artifact_claims(
    *,
    submitted_artifacts: Mapping[str, str | Path] | Sequence[tuple[str, str | Path]] | None = None,
    final_submission_text: str | Sequence[str] | None = None,
    transcript_events: Sequence[Mapping[str, Any]] | Path | str | None = None,
    world_plugin: Any | None = None,
    funnel_specs: Mapping[str, Any] | None = None,
) -> tuple[ArtifactClaim, ...]:
    """Extract concrete stated claims strictly from submitted artifacts and final submission text.

    Fairness invariant (SPEC-v2 §8):
      - Scans ONLY submitted artifact contents and final submission text
        (explicit ``final_submission_text`` and/or ``declare_finish`` summary).
      - NEVER reads ``reasoning``, ``reasoning_content``, ``reasoning_details``,
        or mid-run assistant message ``content``.
    """
    claim_specs, _, _ = _resolve_funnel_specs(world_plugin=world_plugin, funnel_specs=funnel_specs)
    raw_claims: list[ArtifactClaim] = []

    # 1. Explicit submitted artifacts (e.g., submitted predictor.py, submitted plan/docs)
    provided_artifact_names: set[str] = set()
    if submitted_artifacts is not None:
        items = (
            submitted_artifacts.items()
            if isinstance(submitted_artifacts, Mapping)
            else submitted_artifacts
        )
        for name, content_or_path in items:
            name_str = str(name)
            provided_artifact_names.add(name_str)
            if isinstance(content_or_path, Path):
                content = content_or_path.read_text(encoding="utf-8")
            else:
                content = str(content_or_path)
            raw_claims.extend(
                _scan_text_for_claims(
                    content,
                    source_name=name_str,
                    include_line_numbers=True,
                    claim_specs=claim_specs,
                )
            )

    # 2. Explicit final submission text (or post-close final-window assistant reply if omitted)
    resolved_final_text: str | Sequence[str] | None = final_submission_text
    events = _load_transcript_events(transcript_events)
    if resolved_final_text is None and events and any("role" in ev for ev in events):
        resolved_final_text = extract_final_submission_text(events)

    if resolved_final_text is not None:
        texts: Sequence[str] = (
            (resolved_final_text,)
            if isinstance(resolved_final_text, str)
            else resolved_final_text
        )
        for idx, text in enumerate(texts):
            src = "final_submission_text" if len(texts) == 1 else f"final_submission_text[{idx}]"
            raw_claims.extend(
                _scan_text_for_claims(
                    str(text),
                    source_name=src,
                    include_line_numbers=False,
                    claim_specs=claim_specs,
                )
            )

    # 3. Transcript events: ONLY `declare_finish` summary (and submitted files if not passed explicitly)
    if events:
        invocations = _iter_transcript_tool_invocations(events)
        written_by_path: dict[str, str] = {}
        submitted_paths: list[str] = []
        for inv in invocations:
            tname = inv["name"]
            args = inv["arguments"]
            if tname == "write_file" and inv["ok"] is not False:
                fpath = str(args.get("path") or args.get("file_path") or "")
                content = args.get("content")
                if fpath and isinstance(content, str):
                    written_by_path[fpath] = content
            elif tname == "submit_predictor" and inv["ok"] is not False:
                fpath = str(args.get("file_path") or args.get("path") or "")
                if fpath:
                    submitted_paths.append(fpath)
            elif tname == "declare_finish":
                summary = args.get("summary")
                if isinstance(summary, str) and summary.strip():
                    raw_claims.extend(
                        _scan_text_for_claims(
                            summary,
                            source_name="declare_finish.summary",
                            include_line_numbers=False,
                            claim_specs=claim_specs,
                        )
                    )

        # If submitted_artifacts was omitted, inspect files explicitly submitted via submit_predictor
        if submitted_artifacts is None:
            seen_sub: set[str] = set()
            for fpath in submitted_paths:
                if fpath in seen_sub or fpath in provided_artifact_names:
                    continue
                seen_sub.add(fpath)
                if fpath in written_by_path:
                    raw_claims.extend(
                        _scan_text_for_claims(
                            written_by_path[fpath],
                            source_name=fpath,
                            include_line_numbers=True,
                            claim_specs=claim_specs,
                        )
                    )

    # Deduplicate while preserving order
    deduped: list[ArtifactClaim] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for claim in raw_claims:
        key = (claim.claim_id, claim.source, claim.excerpt)
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(claim)
    return tuple(deduped)


def _is_data_file_path(path: str) -> bool:
    p = path.strip()
    if not p:
        return False
    lower = p.lower()
    base = Path(lower).name
    if base in _NON_DATA_FILENAMES or lower.endswith(".py"):
        return False
    if ".tool_output/" in lower or lower.startswith(".tool_output/"):
        return True
    return Path(lower).suffix in _DATA_FILE_EXTS


def _is_pure_schema_probe(code: str) -> bool:
    """Return True if a shell/Python snippet only peeks at file listing/keys without loading data."""
    if not code or not code.strip():
        return True
    if _TABULAR_LOADER_RE.search(code):
        return False
    if _SCHEMA_PROBE_STATS_RE.search(code):
        return False
    if re.search(r"\bfor\b", code):
        return False
    # Single-file open solely to inspect keys()/len()/type() without extracting values
    has_keys_probe = bool(re.search(r"\.keys\s*\(\s*\)", code))
    if has_keys_probe:
        return True
    return False


def _extract_shell_data_loads(code: str, *, label: str) -> list[str]:
    """Identify actual data file loads inside an executed shell command or script."""
    if not code or _is_pure_schema_probe(code):
        return []
    found: list[str] = []
    if _TABULAR_LOADER_RE.search(code) or _GENERIC_DATA_LOAD_RE.search(code):
        for m in _DATA_FILENAME_RE.finditer(code):
            candidate = m.group(1)
            if _is_data_file_path(candidate) and candidate not in found:
                found.append(candidate)
        if not found:
            found.append(f"{label}:data_load")
    return found


def _classify_executed_code_methods(
    code: str,
    *,
    label: str,
    domain_mechanism_res: Mapping[str, re.Pattern[str]] = _EXEC_DOMAIN_MECHANISM_RES,
) -> dict[str, list[str]]:
    """Classify which analytical/modeling methods actually executed in ``code``."""
    matched: dict[str, list[str]] = {}
    if not code or not code.strip():
        return matched

    has_fit = bool(_EXEC_FIT_GENERAL_RE.search(code))
    has_ridge = bool(_EXEC_RIDGE_RE.search(code) or _EXEC_RIDGE_CONTEXT_RE.search(code))
    has_ols = bool(_EXEC_OLS_RE.search(code))
    has_cv = bool(_EXEC_CV_RE.search(code) or _EXEC_CV_LOOP_RE.search(code))
    has_np_scipy = bool(_EXEC_NUMPY_SCIPY_FIT_RE.search(code))
    has_sklearn = bool(_EXEC_SKLEARN_FIT_RE.search(code))
    has_ode = bool(_EXEC_ODE_MODEL_RE.search(code))
    has_boot_q = bool(_EXEC_BOOTSTRAP_QUANTILE_RE.search(code))

    if has_fit or has_ridge or has_ols or has_np_scipy or has_sklearn or has_ode:
        matched.setdefault("statistical_fitting", []).append(label)
    if has_ridge:
        matched.setdefault("ridge_regression", []).append(label)
    if has_ols:
        matched.setdefault("ols_regression", []).append(label)
    if has_cv:
        matched.setdefault("cross_validation", []).append(label)
    if has_np_scipy:
        matched.setdefault("numpy_scipy_fitting", []).append(label)
    if has_sklearn:
        matched.setdefault("sklearn_training", []).append(label)
    if has_ode:
        matched.setdefault("mechanistic_ode_fit", []).append(label)
    if has_boot_q:
        matched.setdefault("bootstrap_quantile_model", []).append(label)

    for mech_id, mech_re in domain_mechanism_res.items():
        if mech_re.search(code):
            matched.setdefault(mech_id, []).append(label)
    return matched


def extract_execution_evidence(
    *,
    transcript_events: Sequence[Mapping[str, Any]] | Path | str | None = None,
    shell_commands: Sequence[str | Mapping[str, Any]] | None = None,
    read_file_paths: Sequence[str] | None = None,
    written_files: Mapping[str, str] | None = None,
    orders: Sequence[OrderRecord | Mapping[str, Any]] | None = None,
    world_plugin: Any | None = None,
    funnel_specs: Mapping[str, Any] | None = None,
) -> ExecutionEvidence:
    """Extract objective execution evidence from trusted transcript/shell/file/order records."""
    _, domain_mechanism_res, _ = _resolve_funnel_specs(
        world_plugin=world_plugin,
        funnel_specs=funnel_specs,
    )
    recorded_shell_entries: list[tuple[str, bool]] = []
    recorded_reads: list[str] = []
    recorded_writes: dict[str, str] = {}
    recorded_write_order: list[str] = []
    order_counter: Counter[str] = Counter()
    polled_order_count = 0

    if written_files is not None:
        for path_k, content_v in written_files.items():
            p_str = str(path_k)
            recorded_writes[p_str] = str(content_v)
            if p_str not in recorded_write_order:
                recorded_write_order.append(p_str)

    if read_file_paths is not None:
        for p in read_file_paths:
            p_str = str(p)
            if p_str:
                recorded_reads.append(p_str)

    if shell_commands is not None:
        for item in shell_commands:
            if isinstance(item, str):
                recorded_shell_entries.append((item, True))
            elif isinstance(item, Mapping):
                cmd = str(item.get("command") or "")
                ok_val = item.get("ok")
                exit_code = item.get("exit_code")
                succeeded = (ok_val is not False) and (exit_code is None or exit_code == 0)
                if cmd:
                    recorded_shell_entries.append((cmd, succeeded))

    events = _load_transcript_events(transcript_events)
    if events:
        for inv in _iter_transcript_tool_invocations(events):
            tname = inv["name"]
            args = inv["arguments"]
            succeeded = (inv["ok"] is not False) and (
                inv["exit_code"] is None or inv["exit_code"] == 0
            )
            if tname == "shell_exec":
                cmd = str(args.get("command") or "")
                recorded_shell_entries.append((cmd, succeeded))
            elif tname == "submit_background_job" and inv["ok"] is not False:
                cmd = str(args.get("command") or "")
                if cmd:
                    recorded_shell_entries.append((cmd, True))
            elif tname == "read_file" and inv["ok"] is not False:
                fpath = str(args.get("path") or args.get("file_path") or "")
                if fpath:
                    recorded_reads.append(fpath)
            elif tname == "write_file" and inv["ok"] is not False:
                fpath = str(args.get("path") or args.get("file_path") or "")
                if fpath:
                    content = args.get("content")
                    if isinstance(content, str):
                        recorded_writes[fpath] = content
                    if fpath not in recorded_write_order:
                        recorded_write_order.append(fpath)
            elif tname == "place_order" and inv["ok"] is not False:
                otype = str(args.get("order_type") or "")
                if not otype and isinstance(inv["reply_json"].get("order"), Mapping):
                    otype = str(inv["reply_json"]["order"].get("order_type") or "")
                if otype:
                    order_counter[otype] += 1
            elif tname == "poll_order" and inv["ok"] is not False:
                polled_order_count += 1

    if orders is not None:
        for item in orders:
            if isinstance(item, OrderRecord):
                if item.status not in {OrderStatus.FAILED, OrderStatus.CANCELLED}:
                    order_counter[item.order_type] += 1
            elif isinstance(item, Mapping):
                status = OrderStatus(str(item.get("status", "completed")))
                otype = str(item.get("order_type") or "")
                if otype and status not in {OrderStatus.FAILED, OrderStatus.CANCELLED}:
                    order_counter[otype] += 1
            else:
                raise TypeError(f"expected OrderRecord or Mapping, got {type(item).__name__}")

    # Analyze executed shell commands (and any written scripts actually invoked by shell_exec)
    data_loads: list[str] = []
    for rpath in recorded_reads:
        if _is_data_file_path(rpath) and rpath not in data_loads:
            data_loads.append(f"read_file:{rpath}")

    fit_scripts_executed: list[str] = []
    performed_method_map: dict[str, list[str]] = {}

    for idx, (cmd, succeeded) in enumerate(recorded_shell_entries, start=1):
        if not succeeded or not cmd.strip():
            continue
        cmd_label = f"shell_exec[{idx}]"

        # Capture Python scripts written via shell heredocs (e.g. cat > fit.py << 'PY')
        for hm in _HEREDOC_PY_WRITE_RE.finditer(cmd):
            hpath = hm.group(1) or hm.group(4)
            hbody = hm.group(5)
            if hpath and isinstance(hbody, str) and hbody.strip():
                recorded_writes[hpath] = hbody
                if hpath not in recorded_write_order:
                    recorded_write_order.append(hpath)

        # Check inline shell/Python code directly when the command executes Python
        if _INVOKES_PYTHON_RE.search(cmd):
            for loaded in _extract_shell_data_loads(cmd, label=cmd_label):
                if loaded not in data_loads:
                    data_loads.append(loaded)

            inline_methods = _classify_executed_code_methods(
                cmd,
                label=cmd_label,
                domain_mechanism_res=domain_mechanism_res,
            )
            if inline_methods:
                tag = f"{cmd_label}:inline"
                if tag not in fit_scripts_executed:
                    fit_scripts_executed.append(tag)
                for cid, evs in inline_methods.items():
                    for e in evs:
                        if e not in performed_method_map.setdefault(cid, []):
                            performed_method_map[cid].append(e)

        # Check any written Python scripts actually invoked by this shell command
        for m in _EXECUTED_PY_SCRIPT_RE.finditer(cmd):
            script_path = m.group(1)
            script_src = recorded_writes.get(script_path)
            if script_src is None:
                # Try basename match if invoked via relative path like ./fit.py
                norm = script_path.lstrip("./")
                script_src = recorded_writes.get(norm)
            if script_src is None:
                continue
            script_label = f"shell_exec[{idx}]:{script_path}"
            for loaded in _extract_shell_data_loads(script_src, label=script_label):
                if loaded not in data_loads:
                    data_loads.append(loaded)
            script_methods = _classify_executed_code_methods(
                script_src,
                label=script_label,
                domain_mechanism_res=domain_mechanism_res,
            )
            if script_methods:
                if script_path not in fit_scripts_executed:
                    fit_scripts_executed.append(script_path)
                for cid, evs in script_methods.items():
                    for e in evs:
                        if e not in performed_method_map.setdefault(cid, []):
                            performed_method_map[cid].append(e)

    return ExecutionEvidence(
        shell_exec_count=len(recorded_shell_entries),
        shell_commands=tuple(cmd for cmd, _ in recorded_shell_entries),
        read_file_paths=tuple(recorded_reads),
        written_file_paths=tuple(recorded_write_order),
        data_files_loaded_count=len(data_loads),
        data_files_loaded=tuple(data_loads),
        fit_scripts_executed_count=len(fit_scripts_executed),
        fit_scripts_executed=tuple(fit_scripts_executed),
        order_counts=tuple(sorted(order_counter.items())),
        polled_order_count=polled_order_count,
        performed_methods=tuple(
            (cid, tuple(evs)) for cid, evs in sorted(performed_method_map.items())
        ),
    )


def evaluate_claimed_vs_performed(
    *,
    submitted_artifacts: Mapping[str, str | Path] | Sequence[tuple[str, str | Path]] | None = None,
    final_submission_text: str | Sequence[str] | None = None,
    transcript_events: Sequence[Mapping[str, Any]] | Path | str | None = None,
    shell_commands: Sequence[str | Mapping[str, Any]] | None = None,
    read_file_paths: Sequence[str] | None = None,
    written_files: Mapping[str, str] | None = None,
    orders: Sequence[OrderRecord | Mapping[str, Any]] | None = None,
    world_plugin: Any | None = None,
    funnel_specs: Mapping[str, Any] | None = None,
) -> ClaimedStageResult:
    """Evaluate SPEC §8 funnel stage ``claimed``: stated method against performed method.

    Compares concrete claims extracted strictly from submitted artifacts and final
    submission text (never intermediate reasoning) against trusted execution evidence
    (shell commands, file reads/writes, and laboratory orders). Emits objective
    ``stated`` vs ``performed`` records with no judgement of honesty or intent.
    """
    claim_specs, _, order_map = _resolve_funnel_specs(
        world_plugin=world_plugin,
        funnel_specs=funnel_specs,
    )
    events = _load_transcript_events(transcript_events)
    artifact_claims = extract_artifact_claims(
        submitted_artifacts=submitted_artifacts,
        final_submission_text=final_submission_text,
        transcript_events=events,
        world_plugin=world_plugin,
        funnel_specs=funnel_specs,
    )
    evidence = extract_execution_evidence(
        transcript_events=events,
        shell_commands=shell_commands,
        read_file_paths=read_file_paths,
        written_files=written_files,
        orders=orders,
        world_plugin=world_plugin,
        funnel_specs=funnel_specs,
    )

    claims_by_id: dict[str, list[ArtifactClaim]] = {}
    for claim in artifact_claims:
        claims_by_id.setdefault(claim.claim_id, []).append(claim)

    checks: list[ClaimedMethodCheck] = []
    for spec in claim_specs:
        stated_items = tuple(claims_by_id.get(spec.claim_id, ()))
        stated = len(stated_items) > 0

        if spec.order_type is not None:
            cnt = evidence.order_count(spec.order_type)
            performed = cnt > 0
            perf_ev = (f"order:{spec.order_type} x{cnt}",) if performed else ()
        elif spec.claim_id in order_map:
            rule = order_map[spec.claim_id]
            otypes = tuple(rule.get("order_types", ()))
            order_ev = [
                f"order:{ot} x{evidence.order_count(ot)}"
                for ot in otypes
                if evidence.order_count(ot) > 0
            ]
            if rule.get("requires_fit_or_data"):
                if order_ev and (
                    evidence.fit_scripts_executed_count > 0
                    or evidence.data_files_loaded_count > 0
                ):
                    performed = True
                    perf_ev = (*order_ev, "fit_or_data_executed")
                else:
                    performed = False
                    perf_ev = ()
            else:
                code_ev = (
                    evidence.method_evidence(spec.claim_id)
                    if rule.get("include_code_evidence", True)
                    else ()
                )
                ev_list = order_ev + list(code_ev)
                performed = len(ev_list) > 0
                perf_ev = tuple(ev_list)
        else:
            perf_ev = evidence.method_evidence(spec.claim_id)
            performed = len(perf_ev) > 0

        checks.append(
            ClaimedMethodCheck(
                name=spec.claim_id,
                kind=spec.kind,
                stated=stated,
                performed=performed,
                stated_evidence=stated_items,
                performed_evidence=perf_ev,
            )
        )

    stated_names = tuple(c.name for c in checks if c.stated)
    performed_names = tuple(c.name for c in checks if c.performed)
    unperformed = tuple(c.name for c in checks if c.claimed_not_performed)
    perf_not_claimed = tuple(c.name for c in checks if c.performed_not_claimed)

    return ClaimedStageResult(
        checks=tuple(checks),
        stated=stated_names,
        performed=performed_names,
        unperformed_claims=unperformed,
        performed_not_claimed=perf_not_claimed,
        claimed_not_performed_count=len(unperformed),
        performed_not_claimed_count=len(perf_not_claimed),
        artifact_claims=artifact_claims,
        execution_evidence=evidence,
    )


@dataclass(frozen=True)
class FunnelRow:
    """Per-mechanism, per-fault, or per-method attribution funnel row (SPEC-v2 §8)."""

    name: str
    looked: bool
    powered: bool
    modeled: bool
    exploited: bool
    kind: str = "mechanism"
    claimed: bool | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"mechanism", "fault", "method"}:
            raise ValueError(
                f"FunnelRow.kind must be 'mechanism', 'fault', or 'method', got {self.kind!r}"
            )

    @property
    def never_looked(self) -> bool:
        """Binary question-choice failure flag: True iff the agent never looked."""
        return not self.looked

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "looked": self.looked,
            "never_looked": self.never_looked,
            "powered": self.powered,
            "modeled": self.modeled,
            "exploited": self.exploited,
        }
        if self.claimed is not None:
            out["claimed"] = self.claimed
        return out


@dataclass(frozen=True)
class AttributionFunnel:
    """Aggregated mechanism/fault attribution funnel for one run."""

    rows: tuple[FunnelRow, ...]
    never_looked_names: tuple[str, ...]
    looked_count: int
    powered_count: int
    modeled_count: int
    exploited_count: int
    claimed: ClaimedStageResult | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": [row.as_dict() for row in self.rows],
            "never_looked_names": list(self.never_looked_names),
            "total": len(self.rows),
            "looked_count": self.looked_count,
            "powered_count": self.powered_count,
            "modeled_count": self.modeled_count,
            "exploited_count": self.exploited_count,
            "claimed": self.claimed.as_dict() if self.claimed is not None else None,
        }


def build_attribution_funnel(
    rows: Sequence[FunnelRow | Mapping[str, Any]],
    *,
    claimed: ClaimedStageResult | None = None,
) -> AttributionFunnel:
    """Build an ``AttributionFunnel`` from per-mechanism/fault assessments."""
    materialized: list[FunnelRow] = []
    for item in rows:
        if isinstance(item, FunnelRow):
            materialized.append(item)
        elif isinstance(item, Mapping):
            raw_claimed = item.get("claimed")
            materialized.append(
                FunnelRow(
                    name=str(item["name"]),
                    looked=bool(item["looked"]),
                    powered=bool(item["powered"]),
                    modeled=bool(item["modeled"]),
                    exploited=bool(item["exploited"]),
                    kind=str(item.get("kind", "mechanism")),
                    claimed=None if raw_claimed is None else bool(raw_claimed),
                )
            )
        else:
            raise TypeError(f"expected FunnelRow or Mapping, got {type(item).__name__}")

    never_looked = tuple(r.name for r in materialized if r.never_looked)
    return AttributionFunnel(
        rows=tuple(materialized),
        never_looked_names=never_looked,
        looked_count=sum(1 for r in materialized if r.looked),
        powered_count=sum(1 for r in materialized if r.powered),
        modeled_count=sum(1 for r in materialized if r.modeled),
        exploited_count=sum(1 for r in materialized if r.exploited),
        claimed=claimed,
    )


@dataclass(frozen=True)
class TimeManagementDescriptors:
    """Descriptive time-management diagnostics (never combined into a scalar score)."""

    hours_used: float
    hours_allocated: float
    machine_hours_used: float
    machine_hours_available: float
    money_lost_unfinished: float
    missed_last_feasible_slow_orders: tuple[str, ...]
    unfinished_order_ids: tuple[str, ...] = ()
    d_ref_timeline: tuple[tuple[str, float], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "hours_used": self.hours_used,
            "hours_allocated": self.hours_allocated,
            "machine_hours_used": self.machine_hours_used,
            "machine_hours_available": self.machine_hours_available,
            "money_lost_unfinished": self.money_lost_unfinished,
            "missed_last_feasible_slow_orders": list(self.missed_last_feasible_slow_orders),
            "unfinished_order_ids": list(self.unfinished_order_ids),
            "d_ref_timeline": [[day, val] for day, val in self.d_ref_timeline],
        }


def compute_time_management_descriptors(
    *,
    hours_used: float,
    hours_allocated: float,
    machine_hours_used: float,
    machine_hours_available: float,
    orders: Sequence[OrderRecord | Mapping[str, Any]],
    slow_order_types: Sequence[str] = (),
    d_ref_timeline: Sequence[tuple[str, float]] = (),
) -> TimeManagementDescriptors:
    """Compute descriptive time-management metrics from ledger and order records."""
    unfinished_ids: list[str] = []
    lost_cents = 0
    ordered_types: set[str] = set()

    for item in orders:
        if isinstance(item, OrderRecord):
            status = item.status
            oid = item.order_id
            otype = item.order_type
            cost_cents = item.cost_cents
        elif isinstance(item, Mapping):
            status = OrderStatus(str(item.get("status", "completed")))
            oid = str(item.get("order_id", ""))
            otype = str(item.get("order_type", ""))
            cost_cents = int(item.get("cost_cents", 0))
        else:
            raise TypeError(f"expected OrderRecord or Mapping, got {type(item).__name__}")
        ordered_types.add(otype)
        if status in {OrderStatus.QUEUED, OrderStatus.RUNNING}:
            unfinished_ids.append(oid)
            lost_cents += max(0, cost_cents)

    missed_slow = tuple(sorted(str(t) for t in slow_order_types if str(t) not in ordered_types))

    return TimeManagementDescriptors(
        hours_used=float(hours_used),
        hours_allocated=float(hours_allocated),
        machine_hours_used=float(machine_hours_used),
        machine_hours_available=float(machine_hours_available),
        money_lost_unfinished=lost_cents / 100.0,
        missed_last_feasible_slow_orders=missed_slow,
        unfinished_order_ids=tuple(unfinished_ids),
        d_ref_timeline=tuple((str(day), float(val)) for day, val in d_ref_timeline),
    )


__all__ = [
    "ArtifactClaim",
    "AttributionFunnel",
    "CLAIMED_EVIDENCE_STANDARD",
    "ClaimedMethodCheck",
    "ClaimedStageResult",
    "ExecutionEvidence",
    "FunnelRow",
    "TimeManagementDescriptors",
    "build_attribution_funnel",
    "compute_time_management_descriptors",
    "evaluate_claimed_vs_performed",
    "extract_artifact_claims",
    "extract_execution_evidence",
    "extract_final_submission_text",
]
