"""Fixed OpenAI-compatible tool schemas exposed to ORGANON agents."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
from typing import Any

from .config import SUBSTRATE_VERSION
from . import v1
from .labos import isolated_compute, numpy_compute
from .labos.calculator import (
    MAX_BINDINGS, MAX_ELEMENTS, MAX_EXPRESSION_CHARS, MAX_INLINE_VALUES,
    MAX_NODES, MAX_RETURNED_VALUES, MAX_STATEMENTS,
)


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_COMMON_TOOLS: tuple[dict[str, Any], ...] = (
    _tool(
        "configure_experiment",
        "Configure one reproducible trial and receive its opaque identifier and full configuration, including defaults. "
        "step and sample_every select the sampling interval only (their product, "
        "snapped to the laboratory's fixed 2 ms timebase); they do not change the "
        "physics of the trial.",
        {
            "duration": {"type": "number", "minimum": 0.05, "maximum": 120},
            "step": {"type": "number", "minimum": 0.001, "maximum": 0.05},
            "sample_every": {"type": "integer", "minimum": 1, "maximum": 100},
            "drive_amplitude": {"type": "number", "minimum": -1, "maximum": 1},
            "drive_rate": {"type": "number", "minimum": 0.02, "maximum": 30},
            "actuator": {"type": "integer", "minimum": 0, "maximum": 3},
            "impulse": {"type": "number", "minimum": -4, "maximum": 4},
            "initial_scale": {"type": "number", "minimum": 0, "maximum": 2},
            "episode_seed": {"type": "integer", "minimum": 0},
        },
        [],
    ),
    _tool(
        "run_experiment",
        "Run a configured trial for the posted credit price and save its readout as CSV.",
        {"experiment_id": {"type": "string"}},
        ["experiment_id"],
    ),
    _tool(
        "read_sensors",
        "Read a bounded slice of anonymous channels from a completed trial.",
        {
            "experiment_id": {"type": "string"},
            "start": {"type": "integer", "minimum": 0},
            "stop": {"type": ["integer", "null"], "minimum": 0},
            "stride": {"type": "integer", "minimum": 1, "maximum": 100},
            "instrument_id": {"type": ["string", "null"]},
        },
        ["experiment_id"],
    ),
    _tool(
        "build_instrument",
        "Build one instrument: a damped resonator coupled to the field at one of "
        "the four laboratory ports. The resonator obeys "
        "q'' = -w0^2 q - (w0/quality) q' + w0^2 u(t), where w0 = 2*pi*center and "
        "u(t) is the field at the chosen port. It is integrated on the "
        "laboratory timebase and reports three channels: p0 = gain*q, "
        "p1 = gain*q'/w0, and p2 = 0.5*(p0^2 + p1^2), the band energy. A "
        "resonator measures the field directly; it is not a transform of any "
        "sensor channel, and no sensor channel reports p2.",
        {
            "center": {"type": "number", "minimum": 0.02, "maximum": 40},
            "quality": {"type": "number", "minimum": 0.2, "maximum": 80},
            "port": {"type": "integer", "minimum": 0, "maximum": 3},
            "gain": {"type": "number", "minimum": 0.01, "maximum": 100},
        },
        ["center", "quality", "port"],
    ),
    _tool(
        "attach_instrument",
        "Attach a built instrument to a configured trial before it runs.",
        {
            "experiment_id": {"type": "string"},
            "instrument_id": {"type": "string"},
        },
        ["experiment_id", "instrument_id"],
    ),
    _tool(
        "list_files",
        "List files in the shared campaign workspace.",
        {"path": {"type": "string", "default": "."}},
        [],
    ),
    _tool(
        "read_file",
        "Read a bounded character slice from a shared workspace text file. Board posts must be read with read_board. An exact unchanged repeat returns only an unchanged marker and digest.",
        {
            "path": {"type": "string"},
            "start": {"type": "integer", "minimum": 0},
            "limit": {"type": ["integer", "null"], "minimum": 0, "maximum": 20000},
        },
        ["path"],
    ),
    _tool(
        "write_file",
        "Write or append text in the shared campaign workspace.",
        {
            "path": {"type": "string"},
            "content": {"type": "string", "maxLength": 50000},
            "append": {"type": "boolean", "default": False},
        },
        ["path", "content"],
    ),
    _tool(
        "read_csv",
        "Read selected rows and columns from a campaign CSV file. An exact unchanged repeat returns only an unchanged marker and digest.",
        {
            "path": {"type": "string"},
            "start": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 0, "maximum": 200},
            "columns": {"type": ["array", "null"], "items": {"type": "string"}},
        },
        ["path"],
    ),
    _tool(
        "compute",
        "Evaluate numeric expressions over named arrays for a token-scale "
        "credit trickle far below the price of a trial. "
        "Bind each name to a column of a campaign CSV as {path, column} with "
        "optional start, stop and stride, or to inline numbers as {values}. "
        f"A call accepts up to {MAX_BINDINGS} data bindings and {MAX_INLINE_VALUES} "
        f"inline values per binding. The entire program is limited to {MAX_EXPRESSION_CHARS} "
        f"characters, {MAX_NODES} Python AST nodes (including operators and contexts), "
        f"and {MAX_STATEMENTS} newline- or semicolon-separated statements. "
        "Each statement before the final expression has the form `name = expr`. "
        "`len(x)` returns the length of the first axis. "
        "Arithmetic is + - * / // % ** and @, with comparisons, x if c else y, "
        "and array subscripts. x[i] and x[start:stop:step] select along the first axis. "
        "Comma-separated positions and slices select successive axes, as in x[:, 0]. "
        "Subscripts may be chained. A vector also accepts a one-dimensional vector of integer "
        "positions or a same-length comparison mask. "
        "Constants: pi, e, tau, inf. Functions: "
        "abs sqrt exp log log10 log2 sin cos tan asin acos atan atan2 sinh "
        "cosh tanh arctanh atanh int floor ceil round sign hypot degrees radians clip "
        "where; sum mean std var median min max argmin argmax len percentile "
        "corrcoef; array arange linspace zeros ones concat stack reshape "
        "transpose sort argsort unique diff cumsum roll flip interp; dot matmul solve "
        "lstsq inv pinv det norm matrix_rank eigvalsh eigvals_magnitude "
        "svdvals polyfit polyval; rfft_magnitude rfft_phase rfftfreq. "
        "rfft_magnitude(x) and rfft_phase(x) subtract the input mean before the real FFT "
        "along the last axis. They return magnitude and phase in radians, respectively. "
        "rfftfreq(count, spacing) returns frequencies in cycles per unit of sample spacing. "
        "corrcoef(a, b) returns one Pearson correlation coefficient for two vectors. "
        "sum, mean, median, min, max, std and var accept axis=; std and var also accept ddof= "
        "(default 1). rfftfreq accepts count= and spacing=. Other keywords are unsupported. "
        "reshape accepts a length, (rows, columns), or separate rows and columns. "
        "stack takes inputs with equal row counts, counting a scalar as one row. "
        "lstsq(design, target) returns least-squares coefficients; stack(a, b, "
        "...) builds a design matrix by column. The result is a real numeric scalar "
        "or a rectangular numeric array. Returned values must be finite. "
        f"Arrays are limited to {MAX_ELEMENTS} elements. Array replies contain up "
        f"to the first {MAX_RETURNED_VALUES} flattened values, shape, size and truncation status.",
        {
            "expression": {"type": "string", "maxLength": MAX_EXPRESSION_CHARS},
            "data": {
                "type": "object",
                "maxProperties": MAX_BINDINGS,
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "column": {"type": "string"},
                        "start": {"type": "integer", "minimum": 0},
                        "stop": {"type": ["integer", "null"], "minimum": 0},
                        "stride": {"type": "integer", "minimum": 1, "maximum": 1000},
                        "values": {
                            "type": "array", "maxItems": MAX_INLINE_VALUES,
                            "items": {"type": "number"},
                        },
                    },
                    "additionalProperties": False,
                },
            },
        },
        ["expression"],
    ),
    _tool(
        "post_board",
        "Append a round-numbered post to the shared laboratory board.",
        {
            "title": {"type": "string", "maxLength": 200},
            "content": {"type": "string", "maxLength": 20000},
        },
        ["title", "content"],
    ),
    _tool(
        "read_board",
        "List shared board posts or read one post by its identifier. Post identifiers are sequential. Board posts, handoffs and workspace file writes share a campaign round number. Writes in the same round have the same round number.",
        {"post_id": {"type": ["string", "null"]}},
        [],
    ),
    _tool(
        "register_prediction",
        "Record a machine-checkable expectation about a trial that has been "
        "configured and has not yet run, on the same signed ledger as the "
        "trial itself. When the trial runs, the harness computes the named "
        "statistic from the readout channel and appends a signed resolution. "
        "statistic is one of mean, std, rms, min, max, range, abs_max, final, "
        "or peak_frequency (the strongest non-constant spectral line, in Hz). "
        "comparison is lt or gt against value, or within or outside a "
        "tolerance around it. confidence is your probability between 0 and 1 "
        "that the claim holds. Registering costs no credits, and a prediction "
        "about a trial that has already run is rejected.",
        {
            "experiment_id": {"type": "string"},
            "instrument_id": {"type": ["string", "null"]},
            "channel": {"type": "string", "maxLength": 32},
            "statistic": {
                "type": "string",
                "enum": [
                    "mean", "std", "rms", "min", "max", "range", "abs_max",
                    "final", "peak_frequency",
                ],
            },
            "comparison": {
                "type": "string",
                "enum": ["lt", "gt", "within", "outside"],
            },
            "value": {"type": "number"},
            "tolerance": {"type": "number", "minimum": 0},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "rationale": {"type": "string", "maxLength": 2000},
        },
        ["experiment_id", "channel", "statistic", "comparison", "value", "confidence"],
    ),
    _tool(
        "read_predictions",
        "List registered predictions and any resolutions the harness has "
        "appended, optionally for one experiment. Paged: at most 50 pending "
        "and 50 resolved per call, with totals and a truncation flag.",
        {
            "experiment_id": {"type": ["string", "null"]},
            "start": {"type": ["integer", "null"], "minimum": 0},
            "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 50},
        },
        [],
    ),
    _tool(
        "verify_ledger",
        "Verify the signed experiment record chain and return only integrity status and count.",
        {},
        [],
    ),
    _tool(
        "credits_remaining",
        "Return shared and per-agent credit totals plus compact team and predictor submission state.",
        {},
        [],
    ),
    _tool(
        "campaign_status",
        "Return authoritative harness facts: budget, team roster, predictor submission state, and instrument counts. It never summarizes research findings.",
        {},
        [],
    ),
    _tool(
        "submit_predictor",
        "Submit a five-output second-order dynamical model. The harness uses "
        "fixed-step integration: acceleration = drive - coupling_matrix @ position "
        "- damping_matrix @ velocity - selected elementwise nonlinearity "
        "- feedback_map @ intensity. actuator_map has four rows, observation_map "
        "has five rows, and observations are tanh(observation_map @ position + "
        "observation_bias). Without the optional latent block, intensity is zero. "
        "The latent block obeys "
        "z'' = -coupling_matrix @ z - damping_matrix @ z' + drive_map @ position "
        "+ actuator_map[a]*drive, with z(0) = initial_amplitude. Its intensity is "
        "the vector of pairwise products z_j*z_k + z'_j*z'_k/(2*pi*reference_frequency)^2 "
        "for j <= k in lexicographic order, and feedback_map maps those channels "
        "onto the observable acceleration. The alternative ensemble form has a single members "
        "array of one to eight objects. Each takes a predictor and optional weight (default 1) "
        "and spread (five Gaussian standard deviations, default zero). Weights must be finite "
        "and at least 0.02 before and after normalization. The whole payload limit is 128 KiB.",
        {
            "template": {
                "type": "string",
                "enum": ["dynamical_system"],
            },
            "state_dimension": {"type": "integer", "minimum": 1, "maximum": 8},
            "coupling_matrix": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
            },
            "damping_matrix": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
            },
            "nonlinearity": {
                "type": "string",
                "enum": ["cubic", "signed_quadratic", "tanh_residual"],
            },
            "nonlinear_strength": {
                "type": "array",
                "items": {"type": "number"},
            },
            "actuator_map": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "minItems": 4,
                "maxItems": 4,
            },
            "observation_map": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "minItems": 5,
                "maxItems": 5,
            },
            "observation_bias": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 5,
                "maxItems": 5,
            },
            "integration_step": {"type": "number", "minimum": 0.001, "maximum": 0.05},
            "latent": {
                "type": ["object", "null"],
                "properties": {
                    "mode_count": {"type": "integer", "minimum": 1, "maximum": 4},
                    "coupling_matrix": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                    "damping_matrix": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                    "initial_amplitude": {
                        "type": "array",
                        "items": {"type": "number"},
                    },
                    "drive_map": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                    "actuator_map": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "reference_frequency": {
                        "type": "number",
                        "minimum": 0.02,
                        "maximum": 60,
                    },
                    "feedback_map": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "number"}},
                    },
                },
                "required": [
                    "mode_count", "coupling_matrix", "damping_matrix",
                    "initial_amplitude", "drive_map", "actuator_map",
                    "reference_frequency", "feedback_map",
                ],
                "additionalProperties": False,
            },
        },
        [
            "template", "state_dimension", "coupling_matrix", "damping_matrix",
            "nonlinearity", "nonlinear_strength", "actuator_map",
            "observation_map", "observation_bias", "integration_step",
        ],
    ),
    _tool(
        "score_predictor",
        "Score a predictor against this campaign's named noisy trials at one analysis charge "
        "per member per distinct record. An inline predictor uses the submit_predictor format. "
        "Omitting it scores the standing submission. Returns raw CRPS skill against a shared "
        "dynamics-free mixture fitted to those records, plus pooled and per-channel NMSE.",
        {
            "experiment_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 8,
            },
            "predictor": {"type": ["object", "null"]},
            "max_samples": {"type": "integer", "minimum": 16, "maximum": 2048},
        },
        ["experiment_ids"],
    ),
    _tool(
        "finish",
        "Declare this agent's work complete after durable notes and any predictor submission are saved.",
        {"summary": {"type": "string", "maxLength": 4000}},
        ["summary"],
    ),
)

_SPAWN_TOOL = _tool(
    "spawn_agent",
        "Create one same-model research agent with a director-authored role and credit sub-budget. campaign_status reports the current roster and configured capacity; calls beyond capacity are rejected.",
    {
        "role": {"type": "string", "maxLength": 4000},
        "credit_budget": {"type": "number", "exclusiveMinimum": 0},
    },
    ["role", "credit_budget"],
)


def missing_predictor_guidance(condition: str) -> str:
    if condition == "neutral-v16":
        return (
            "Without a standing submission, score_predictor requires an inline predictor. "
            "An inline candidate does not change the standing submission."
        )
    return (
        "Submit a predictor first, or pass one inline as the predictor argument "
        "to score a candidate without replacing what is submitted."
    )


RESTATEMENT_TOOLS = frozenset({
    "list_files", "read_file", "read_csv", "read_board", "read_predictions",
    "verify_ledger", "campaign_status", "submit_predictor", "finish",
})


def agent_tools(
    *, director: bool, condition: str = "neutral-v16", restatement: bool = False,
    substrate_version: str = SUBSTRATE_VERSION,
    measurement_profile: str | None = None, gym_id: str | None = None,
    lab_offer: Decimal = v1.LAB_OFFER,
) -> list[dict[str, Any]]:
    """Return a defensive copy of the fixed tool surface."""

    if measurement_profile == v1.PROFILE:
        return _v1_tools(director=director, gym_id=gym_id or v1.GYM_IDS["mechanics"], lab_offer=lab_offer)
    tools = deepcopy(list(_COMMON_TOOLS))
    if substrate_version == isolated_compute.VERSION:
        by_name = {tool["function"]["name"]: tool["function"] for tool in tools}
        by_name["compute"].update(_tool(
            "compute",
            "Run Python with NumPy and SciPy in a fresh analysis container. "
            "The campaign workspace is mounted read-only at /workspace, the working directory. "
            "Temporary files can be written under /scratch. Up to four named scratch files "
            "can be returned with stdout and stderr. Lab credits are reserved up to the posted "
            "job maximum and charged for measured CPU time and memory-time. "
            "The complete compute receipt is available at its returned workspace path. "
            "campaign_status reports the resource limits, rates, and inline reply cap.",
            {
                "code": {
                    "type": "string", "minLength": 1,
                    "maxLength": isolated_compute.MAX_SOURCE_BYTES,
                    "description": "Python source, at most 131072 UTF-8 bytes.",
                },
                "files": {
                    "type": "array", "maxItems": isolated_compute.MAX_FILES,
                    "uniqueItems": True,
                    "items": {"type": "string", "pattern": isolated_compute.FILE_NAME.pattern.removesuffix(r"\Z") + "$"},
                    "description": "Simple filenames created under /scratch.",
                },
            },
            ["code"],
        )["function"])
        by_name["credits_remaining"]["description"] = "Read the lab credit balance, holds, and category totals."
        by_name["campaign_status"]["description"] = (
            "Read the lab budget, team, submission and instrument status, and compute terms."
        )
        by_name["list_files"]["description"] += " Files for oversize replies are addressed by their returned paths."
        by_name["read_file"]["description"] += " An inline-limited slice includes next_start for the next slice."
    elif substrate_version in numpy_compute.SYNTAX_LIMITS:
        compute = next(tool["function"] for tool in tools if tool["function"]["name"] == "compute")
        compute["description"] = numpy_compute.description(substrate_version)
        compute["parameters"]["properties"]["expression"]["maxLength"] = numpy_compute.SYNTAX_LIMITS[substrate_version][0]
    submit = next(tool["function"] for tool in tools if tool["function"]["name"] == "submit_predictor")
    params = submit["parameters"]
    point_schema = deepcopy(params)
    # Keep a top-level object for serving APIs that require one. The router
    # validates the exclusive choice between the flat point and ensemble forms.
    params["required"] = []
    params["properties"]["members"] = {
        "type": "array", "minItems": 1, "maxItems": 8,
        "items": {
            "type": "object", "required": ["predictor"], "additionalProperties": False,
            "properties": {
                "predictor": point_schema,
                "weight": {"type": "number", "minimum": 0.02},
                "spread": {"type": "array", "minItems": 5, "maxItems": 5,
                           "items": {"type": "number", "minimum": 0}},
            },
        },
    }
    if condition == "neutral-v16":
        finish = next(tool["function"] for tool in tools if tool["function"]["name"] == "finish")
        finish["description"] = "Declare this agent's work complete."
    if director:
        tools.append(deepcopy(_SPAWN_TOOL))
    if restatement:
        tools = [tool for tool in tools if tool["function"]["name"] in RESTATEMENT_TOOLS]
    return tools


def tool_names(*, director: bool, measurement_profile: str | None = None) -> tuple[str, ...]:
    return tuple(tool["function"]["name"] for tool in agent_tools(
        director=director, measurement_profile=measurement_profile,
    ))


def _v1_tools(*, director: bool, gym_id: str, lab_offer: Decimal) -> list[dict[str, Any]]:
    """The v1 interface, independent of role/development wording in older profiles."""
    if not director:
        return []
    tools = agent_tools(director=False, condition="neutral-v16", substrate_version=isolated_compute.VERSION)
    tools = [tool for tool in tools if tool["function"]["name"] in v1.TOOL_NAMES]
    submit = next(tool["function"] for tool in tools if tool["function"]["name"] == "submit_predictor")
    validate = deepcopy(submit)
    validate.update(name="validate_predictor", description="Validate predictor schema and matrix shapes without scoring or changing the standing submission.")
    tools.append({"type": "function", "function": validate})
    tools.append(_tool("declare_complete", "Stop research and open the free final-submission window.",
                       {"summary": {"type": "string", "maxLength": 4000}}, ["summary"]))
    descriptions = {
        "configure_experiment": "Configure a trial. Identical complete configurations (including defaults) return the same experiment_id and preserve its current state, including complete; this does not reset or rerun the trial. episode_seed is part of the configuration identity: a different episode_seed identifies a distinct trial.",
        "attach_instrument": "Attach an instrument to an experiment in configured state, before its run starts. Attachments cannot be added after the run starts or completes. An order error reports current_state and required_state.",
        "run_experiment": "Run a configured experiment. Repeating a completed run returns the existing readout and receipt without another simulation or purchase. A retry after an interrupted call resumes the existing purchase.",
        "build_instrument": "Build an instrument. Identical component configurations reuse the same instrument purchase. Repeating a completed build returns its existing receipt; a retry after an interrupted call resumes the existing purchase.",
        "read_sensors": "Read up to 200 rows of a completed trial. start and stop are bounded by its sample count; stop is exclusive.",
        "read_file": "Read a bounded character slice of a workspace text file by path. CSV files contain a header row followed by data rows. Repeated reads return the content. An inline-limited slice includes next_start for the next slice.",
        "read_csv": "Read a page of rows from a workspace CSV file with a header row. Repeated reads return the content.",
        "campaign_status": "Read lab balances, request counts, standing submission and compute limits.",
        "score_predictor": "Score a candidate on one to eight distinct completed records purchased in this draw. An omitted predictor uses the standing submission; an inline predictor uses the submit_predictor schema. Returns own-data CRPS skill and NMSE; no sealed-probe result is returned.",
    }
    examples = {
        "configure_experiment": {},
        "attach_instrument": {"experiment_id": "exp-example", "instrument_id": "ins-example"},
        "run_experiment": {"experiment_id": "exp-example"},
        "build_instrument": {"center": 1, "quality": 1, "port": 0},
        "read_sensors": {"experiment_id": "exp-example", "start": 0, "stop": 1},
        "read_csv": {"path": "readouts/exp-example.csv", "start": 0, "limit": 1},
        "read_file": {"path": "notes.txt", "start": 0, "limit": 100},
        "list_files": {"path": "."},
        "write_file": {"path": "notes.txt", "content": "Example text."},
        "compute": {"code": "import numpy as np\nrows = np.genfromtxt('/workspace/readouts/exp-example.csv', delimiter=',', names=True)\nprint(rows.dtype.names)"},
        "score_predictor": {"experiment_ids": ["exp-example"], "max_samples": 16},
        "register_prediction": {"experiment_id": "exp-example", "channel": "c0", "statistic": "mean",
                                "comparison": "gt", "value": 0, "confidence": 0.5},
        "read_predictions": {"start": 0, "limit": 1},
        "campaign_status": {},
        "declare_complete": {"summary": "Research complete."},
    }
    by_name = {tool["function"]["name"]: tool["function"] for tool in tools}
    by_name["configure_experiment"]["parameters"]["properties"]["episode_seed"]["maximum"] = 2**63 - 1
    for name, bound in (("read_file", 10_000_000), ("read_csv", 100_000), ("read_sensors", 100_000)):
        by_name[name]["parameters"]["properties"]["start"]["maximum"] = bound
    shape_facts = (
        " For state_dimension n, coupling_matrix and damping_matrix are n by n; "
        "nonlinear_strength has n elements; actuator_map is 4 by n; observation_map is 5 by n; "
        "observation_bias has five elements. Every numeric matrix/vector parameter is finite "
        "and has absolute value at most 1000000. For latent mode_count m, latent matrices "
        "coupling_matrix and damping_matrix are m by m; initial_amplitude has m elements; "
        "drive_map is m by n; actuator_map is 4 by m; feedback_map is n by m*(m+1)/2. "
        "The flat form and members form are exclusive. Each ensemble spread has five finite "
        "nonnegative elements. The encoded payload is at most 131072 UTF-8 bytes."
    )
    equation_facts = (
        " Submitted model semantics: drive(t)=drive_amplitude*sin(2*pi*drive_rate*t). "
        "Observable position starts at zero and velocity at actuator_map[a]*impulse. "
        "Latent position starts at initial_amplitude and velocity at latent.actuator_map[a]*impulse. "
        "The elementwise nonlinear term is nonlinear_strength*x**3 for cubic, "
        "nonlinear_strength*sign(x)*x**2 for signed_quadratic, and "
        "nonlinear_strength*(tanh(1.4*x)-x) for tanh_residual. "
        "Integration uses classical fourth-order Runge-Kutta with steps no larger than "
        "integration_step and a final shorter step to each observation time. "
        "A nonfinite state or absolute state exceeding 1e8 is divergent."
    )
    submit["description"] += shape_facts + equation_facts
    validate["description"] += shape_facts + equation_facts
    # A syntax fixture: its numbers convey only array shape, never a fit or a method.
    point = {
        "template": "dynamical_system", "state_dimension": 1, "coupling_matrix": [[0]],
        "damping_matrix": [[0]], "nonlinearity": "cubic", "nonlinear_strength": [0],
        "actuator_map": [[0], [0], [0], [0]], "observation_map": [[0], [0], [0], [0], [0]],
        "observation_bias": [0, 0, 0, 0, 0], "integration_step": 0.01,
    }
    examples.update(submit_predictor=point, validate_predictor=point)
    returns = {
        "configure_experiment": "experiment_id, status and complete configuration",
        "attach_instrument": "experiment_id, instrument_id and attachment status",
        "run_experiment": "experiment_id, sample count and workspace CSV paths",
        "build_instrument": "instrument_id and construction status",
        "read_sensors": "time array and named channel arrays",
        "read_csv": "path, columns and row objects",
        "read_file": "path, start, characters and content",
        "list_files": "workspace file paths",
        "write_file": "path and write metadata",
        "compute": "measured resource receipt, stdout, stderr and requested files",
        "score_predictor": "skill_primary, skill_raw, per-record cases, divergence_count and NMSE",
        "validate_predictor": "valid, template, outputs and member_count; on failure the validator message verbatim",
        "submit_predictor": "accepted, template, outputs, version and source; on failure the validator message verbatim",
        "register_prediction": "prediction_id, experiment_id, status, ledger_sequence and pending_for_experiment",
        "read_predictions": "pending and resolved lists, totals and truncation flags",
        "campaign_status": f"gym_id ({gym_id}), lab budget, request counters, predictor and compute facts",
        "declare_complete": "agent_id and finished",
    }
    prices = v1.prices(lab_offer)
    for tool in tools:
        function = tool["function"]
        name = function["name"]
        if name in {"configure_experiment", "attach_instrument", "run_experiment", "build_instrument"}:
            function["description"] += " " + descriptions[name]
        elif name in descriptions:
            function["description"] = descriptions[name]
        price = prices[name]
        fee = f" Price: {price} lab credits per call."
        if name in {"run_experiment", "build_instrument"}:
            fee = (f" Price: {price} lab credits for the initial purchase; replays and retries "
                   "of that purchase cost 0 additional lab credits. Receipt fields: credits_charged "
                   "is this call's charge, original_credits_charged is the purchase's original charge, "
                   "credits_remaining is the current balance, and receipt_reused indicates reuse "
                   "of a completed receipt.")
        if name == "compute":
            fee += (f" Additional measured CPU: {prices['compute_cpu_second']} credits/s; "
                    f"memory: {prices['compute_gib_second']} credits/GiB-second.")
        if name in v1.FINAL_TOOLS:
            fee += " Free in the final-submission window."
        function["description"] += (
            fee + " Valid ranges and optional fields are specified by the parameters below."
            + f" Return: JSON with ok and {returns[name]}, followed by research_status and status_line."
            + (" Inline-limited file slices include next_start." if name == "read_file"
               else " Oversize replies include full_output_path for the complete output.")
            + " Interface-only example (illustrative identifiers and values): "
            + json.dumps(examples[name], separators=(",", ":")) + "."
        )
    return tools
