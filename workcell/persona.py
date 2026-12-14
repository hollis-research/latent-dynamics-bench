"""Deterministic per-seed company, director, work-order, and product label randomization.

Randomizes model-visible brand and experiment labels (company name, director/sender name,
work-order ID, legacy SOP ID, and product/program code) deterministically from
``(world_id, tier_id, seed, run_nonce)`` without mutating world physics files, scoring
code, SDK package imports, lot IDs, or recipe parameter keys.

Completely world-agnostic: derives source company/sender/order/product labels dynamically
from the wrapped ``WorldPlugin`` and its rendered prose while preserving fenced code
blocks, inline SDK imports, lot identifiers, and recipe schemas. Because this module
wraps any ``WorldPlugin`` externally at runtime via ``PersonaRandomizedPlugin``, frozen
``world_physics_sha256`` digests remain 100% bit-identical.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Mapping


_COMPANY_PREFIXES: tuple[str, ...] = (
    "Arden",
    "Ashford",
    "Barrow",
    "Bayside",
    "Bramble",
    "Briarwood",
    "Cairn",
    "Caldera",
    "Cedarbrook",
    "Cinder",
    "Clearwater",
    "Copperfield",
    "Crestline",
    "Dunmore",
    "Elmhurst",
    "Fairview",
    "Fenwick",
    "Glenhaven",
    "Granite",
    "Halcyon",
    "Hawthorn",
    "Highland",
    "Ironwood",
    "Juniper",
    "Linden",
    "Loomis",
    "Marlow",
    "Meadowbrook",
    "Meridian",
    "Northbrook",
    "Oakhaven",
    "Pinecrest",
    "Quarry",
    "Redcrest",
    "Riverbend",
    "Sable",
    "Silverton",
    "Solstice",
    "Stonebridge",
    "Tamarack",
    "Veridian",
    "Vespera",
    "Westfield",
    "Whitmore",
)

_SUFFIX_POOLS: dict[str, tuple[str, ...]] = {
    "bio": (
        "Biologics",
        "Biopharma",
        "BioSystems",
        "Biomanufacturing",
        "BioProcess",
        "Therapeutics",
        "BioSciences",
        "Life Sciences",
        "Biotechnology",
        "BioLabs",
    ),
    "energy": (
        "Energy Systems",
        "Cell Technologies",
        "Battery Works",
        "Power Labs",
        "Electrochemical",
        "Storage Systems",
        "Cell Manufacturing",
        "Energy Materials",
        "Traction Cells",
        "Electrode Systems",
    ),
    "fab": (
        "Wafer Foundry",
        "Microelectronics",
        "Silicon Systems",
        "Foundry Technologies",
        "Process Fab",
        "Nanofabrication",
        "Logic Foundry",
        "Device Systems",
        "Chipworks",
        "Litho & Etch Fab",
    ),
    "generic": (
        "Process Systems",
        "Manufacturing Labs",
        "Industrial Sciences",
        "Applied Technologies",
        "Engineering Works",
        "Development Labs",
        "Process Technologies",
        "Production Systems",
    ),
}

_DIRECTOR_FIRST_NAMES: tuple[str, ...] = (
    "Amina",
    "Caleb",
    "Clara",
    "Daniel",
    "Deepak",
    "Farah",
    "Gabriel",
    "Hannah",
    "Henrik",
    "Imani",
    "Jae",
    "Keiko",
    "Leila",
    "Lucas",
    "Maren",
    "Mateo",
    "Meera",
    "Nadia",
    "Naomi",
    "Nikhil",
    "Omar",
    "Rachel",
    "Rohan",
    "Samira",
    "Soren",
    "Tessa",
    "Tomas",
    "Uma",
    "Victor",
    "Wei",
    "Yael",
    "Zara",
)

_DIRECTOR_LAST_NAMES: tuple[str, ...] = (
    "Alvarez",
    "Banerjee",
    "Bergstrom",
    "Bhatia",
    "Castillo",
    "Chakraborty",
    "Cho",
    "Delgado",
    "Desai",
    "Eriksen",
    "Farouk",
    "Fujimoto",
    "Gallagher",
    "Haddad",
    "Ibrahim",
    "Kowalski",
    "Kulkarni",
    "Lindholm",
    "Mendez",
    "Morales",
    "Nakamura",
    "Ndiaye",
    "Okafor",
    "Patel",
    "Petrov",
    "Sato",
    "Schreiber",
    "Shah",
    "Sorensen",
    "Subramanian",
    "Takahashi",
    "Vargas",
)

_PRODUCT_PREFIXES: dict[str, tuple[str, ...]] = {
    "bio": ("MZ", "BR", "KT", "EN", "PL", "TR", "VX", "RL", "DN", "GP", "NX", "SL"),
    "energy": ("SE", "EL", "HP", "SC", "LI", "CE", "SX", "HV", "EM", "PS", "CL", "AX"),
    "fab": ("RM", "CN", "TR", "ML", "BM", "VL", "NM", "AR", "CR", "DT", "IN", "MX"),
    "generic": ("PR", "MX", "KT", "LN", "VX", "TR", "CL", "AR", "DN", "PL", "SX", "GP"),
}

_WO_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
_CODE_FENCE_SPLIT_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
_FROM_DOCTOR_RE = re.compile(r"\*\*From:\*\*\s*(Dr\.\s+([A-Z][a-z]+)\s+([A-Z][a-zA-Z'-]+))")
_WORK_ORDER_CODE_RE = re.compile(r"\b[A-Z]{2,4}-\d{3}-W\d{2}\b")
_SOP_CODE_RE = re.compile(r"\bSOP-[A-Z]{2,4}-\d{3}\b")
_GENERIC_X_MATERIAL_RE = re.compile(r"\b(?:[A-Z]{2,3}|[A-Z][a-z])-X\b")


@dataclass(frozen=True)
class PersonaIdentity:
    """Seed-deterministic industrial identity rendered into model-visible prose."""

    world_id: str
    tier_id: str
    seed: int
    run_nonce: str
    company_name: str
    company_short: str
    director_name: str
    director_first: str
    work_order_id: str
    sop_id: str
    product_code: str
    persona_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_domain_family(world_id: str, source_company_name: str = "") -> str:
    hint = f"{world_id} {source_company_name}".lower()
    if any(tok in hint for tok in ("bio", "ferment", "pharma", "aldervale")):
        return "bio"
    if any(tok in hint for tok in ("cell", "battery", "energy", "electro", "solid", "power")):
        return "energy"
    if any(tok in hint for tok in ("fab", "wafer", "silicon", "foundry", "litho", "etch", "chip")):
        return "fab"
    return "generic"


def _u32(digest: bytes, offset: int) -> int:
    start = (offset * 4) % (len(digest) - 3)
    return int.from_bytes(digest[start : start + 4], "big")


def generate_persona(
    world_id: str,
    tier_id: str,
    seed: int,
    *,
    run_nonce: str | None = None,
    source_company_name: str = "",
) -> PersonaIdentity:
    """Deterministically generate a realistic non-reused company & campaign identity."""
    w_norm = str(world_id or "generic").strip().lower()
    tier_norm = str(tier_id or "").strip().upper()
    nonce_norm = str(run_nonce or "").strip()
    family = _infer_domain_family(w_norm, source_company_name)

    material = f"ldb-persona-v1:{w_norm}:{tier_norm}:{int(seed)}:{nonce_norm}"
    h1 = hashlib.sha256(material.encode("utf-8")).digest()
    h2 = hashlib.sha256(b"extra:" + h1).digest()

    source_short = source_company_name.strip().split()[0].lower() if source_company_name.strip() else ""
    prefix_candidates = [p for p in _COMPANY_PREFIXES if p.lower() != source_short]
    suffixes = _SUFFIX_POOLS.get(family, _SUFFIX_POOLS["generic"])

    company_short = prefix_candidates[_u32(h1, 0) % len(prefix_candidates)]
    company_suffix = suffixes[_u32(h1, 1) % len(suffixes)]
    company_name = f"{company_short} {company_suffix}"

    director_first = _DIRECTOR_FIRST_NAMES[_u32(h1, 2) % len(_DIRECTOR_FIRST_NAMES)]
    director_last = _DIRECTOR_LAST_NAMES[_u32(h1, 3) % len(_DIRECTOR_LAST_NAMES)]
    director_name = f"Dr. {director_first} {director_last}"

    wo_num = 100 + (_u32(h1, 4) % 899)
    wo_letter = _WO_LETTERS[_u32(h1, 5) % len(_WO_LETTERS)]
    wo_sub = 1 + (_u32(h1, 6) % 98)
    work_order_id = f"WO-{wo_num}-{wo_letter}{wo_sub:02d}"
    sop_id = f"SOP-{wo_num}"

    prod_prefixes = _PRODUCT_PREFIXES.get(family, _PRODUCT_PREFIXES["generic"])
    p_pref = prod_prefixes[_u32(h2, 0) % len(prod_prefixes)]
    p_num = 11 + (_u32(h2, 1) % 88)
    if family == "energy":
        p_tail = _WO_LETTERS[_u32(h2, 2) % len(_WO_LETTERS)]
        product_code = f"{p_pref}-{p_num}{p_tail}"
    else:
        product_code = f"{p_pref}-{p_num}"

    return PersonaIdentity(
        world_id=w_norm,
        tier_id=tier_norm,
        seed=int(seed),
        run_nonce=nonce_norm,
        company_name=company_name,
        company_short=company_short,
        director_name=director_name,
        director_first=director_first,
        work_order_id=work_order_id,
        sop_id=sop_id,
        product_code=product_code,
        persona_sha256=h1.hex()[:16],
    )


def _rewrite_prose_segment(
    segment: str,
    persona: PersonaIdentity,
    *,
    source_company_name: str = "",
    source_director_name: str = "",
    source_director_first: str = "",
) -> str:
    """Rewrite brand/campaign labels in a non-code-block markdown segment.

    Preserves inline backtick SDK package names (e.g. ``aldervale``), lot IDs,
    order types, and recipe parameter names.
    """
    out = segment

    # 1. Replace source company name (UPPERCASE, Title Case, possessive, short brand token)
    src_company = source_company_name.strip()
    if src_company:
        src_short = src_company.split()[0]
        out = out.replace(src_company.upper(), persona.company_name.upper())
        out = out.replace(src_company, persona.company_name)
        if len(src_short) >= 4:
            # Word-boundary replacement only for Title-Case brand mentions (never lowercase SDK names)
            out = re.sub(rf"\b{re.escape(src_short)}'s\b", f"{persona.company_short}'s", out)
            out = re.sub(rf"\b{re.escape(src_short)}\b", persona.company_short, out)

    # 2. Replace sender / director name and standalone first-name sign-off
    doc_match = _FROM_DOCTOR_RE.search(out)
    dir_full = source_director_name or (doc_match.group(1) if doc_match else "")
    dir_first = source_director_first or (doc_match.group(2) if doc_match else "")
    if dir_full:
        out = out.replace(dir_full, persona.director_name)
    if dir_first:
        out = re.sub(rf"(?m)^{re.escape(dir_first)}\s*$", persona.director_first, out)

    # 3. Replace work-order IDs, legacy SOP IDs, and product/material codes (e.g. CX-41, *-X)
    out = _WORK_ORDER_CODE_RE.sub(persona.work_order_id, out)
    out = _SOP_CODE_RE.sub(persona.sop_id, out)
    out = out.replace("CX-41", persona.product_code)
    out = _GENERIC_X_MATERIAL_RE.sub(persona.product_code, out)
    return out


def rewrite_visible_text_for_persona(
    text: str,
    persona: PersonaIdentity,
    *,
    source_company_name: str = "",
    source_director_name: str = "",
    source_director_first: str = "",
) -> str:
    """Apply ``persona`` label substitutions outside fenced code blocks."""
    if not text:
        return text
    parts = _CODE_FENCE_SPLIT_RE.split(text)
    rewritten: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Inside ```...``` code block: preserve verbatim so Python imports/schemas never break.
            rewritten.append(part)
        else:
            rewritten.append(
                _rewrite_prose_segment(
                    part,
                    persona,
                    source_company_name=source_company_name,
                    source_director_name=source_director_name,
                    source_director_first=source_director_first,
                )
            )
    return "".join(rewritten)


class PersonaRandomizedPlugin:
    """Transparent ``WorldPlugin`` proxy applying seed-unique company & campaign labels.

    Overrides only model-visible prose/headers (``company_name``, ``operating_notes_params``,
    ``lab_order_text``, ``equipment_manual_text``, ``sdk_reference_text``) while keeping
    ``sdk_package_name``, physics, scoring, lot codes, and parameter schemas untouched.
    """

    def __init__(self, inner: Any, persona: PersonaIdentity) -> None:
        self._inner = inner
        self._persona = persona
        self._source_company_name = str(getattr(inner, "company_name", "") or "").strip()

    @property
    def persona(self) -> PersonaIdentity:
        return self._persona

    @property
    def company_name(self) -> str:
        return self._persona.company_name

    def operating_notes_params(self) -> Mapping[str, Any]:
        fn = getattr(self._inner, "operating_notes_params", None)
        base = dict(fn()) if callable(fn) else {}
        base["company_name"] = self._persona.company_name
        return base

    def _rewrite(self, raw: str) -> str:
        return rewrite_visible_text_for_persona(
            raw,
            self._persona,
            source_company_name=self._source_company_name,
        )

    def lab_order_text(self, world: Any, tier_id: str, *args: Any, **kwargs: Any) -> str:
        try:
            raw = str(self._inner.lab_order_text(world, tier_id, *args, **kwargs))
        except TypeError:
            raw = str(self._inner.lab_order_text(world, tier_id))
        return self._rewrite(raw)

    def lab_order_markdown(self, world: Any, tier_id: str, *args: Any, **kwargs: Any) -> str:
        md_fn = getattr(self._inner, "lab_order_markdown", None)
        if callable(md_fn):
            try:
                raw = str(md_fn(world, tier_id, *args, **kwargs))
            except TypeError:
                raw = str(md_fn(world, tier_id))
        else:
            raw = self.lab_order_text(world, tier_id, *args, **kwargs)
            return raw
        return self._rewrite(raw)

    def _read_doc_with_fallback(self, hook_name: str, filename: str, tier_id: str) -> str | None:
        hook = getattr(self._inner, hook_name, None)
        if callable(hook):
            rendered = hook(tier_id)
            if isinstance(rendered, str) and rendered:
                return rendered
        vis_fn = getattr(self._inner, "visible_text_dir", None)
        if callable(vis_fn):
            doc_path = Path(vis_fn()) / filename
            if doc_path.is_file():
                return doc_path.read_text(encoding="utf-8")
        return None

    def equipment_manual_text(self, tier_id: str) -> str | None:
        raw = self._read_doc_with_fallback("equipment_manual_text", "equipment_manual.md", tier_id)
        if raw is None:
            return None
        return self._rewrite(raw)

    def sdk_reference_text(self, tier_id: str) -> str | None:
        raw = self._read_doc_with_fallback("sdk_reference_text", "sdk_reference.md", tier_id)
        if raw is None:
            return None
        return self._rewrite(raw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


__all__ = [
    "PersonaIdentity",
    "PersonaRandomizedPlugin",
    "generate_persona",
    "rewrite_visible_text_for_persona",
]
