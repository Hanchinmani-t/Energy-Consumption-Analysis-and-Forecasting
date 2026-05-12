from __future__ import annotations

import ast
import csv
import html
import json
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from graphify.analyze import god_nodes, suggest_questions, surprising_connections
from graphify.build import build_from_json
from graphify.cluster import cluster, score_all
from graphify.export import to_html, to_json, to_obsidian
from graphify.extract import extract
from graphify.report import generate


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "graphify-out"
NOTEBOOK_CODE_DIR = OUT / "notebook_code"
DOCS_DIR = OUT / "converted_docs"

PROJECT = "Energy Consumption Forecasting Project"

CONCEPT_KEYWORDS = {
    "Hourly Energy Consumption Data": ["hourly", "energy consumption", "mw", "datetime", "pjme"],
    "PJM Load Forecasting": ["pjm", "pjme", "pjmw", "pjm_load"],
    "Random Forest Regressor": ["randomforest", "random forest", "randomforestregressor"],
    "XGBoost Regressor": ["xgboost", "xgbregressor", "xgb"],
    "Linear Regression": ["linearregression", "linear regression"],
    "Lag Features": ["lag", "shift("],
    "Rolling Features": ["rolling", "rolling_mean", "rolling_std"],
    "Calendar Features": ["hour", "dayofweek", "weekday", "month", "year", "quarter"],
    "Train Test Split": ["train_test_split", "70-30", "80-20", "90-10", "95-05"],
    "RMSE": ["rmse", "root mean squared error"],
    "MAPE": ["mape", "mean absolute percentage error"],
    "Residual Analysis": ["residual", "error distribution"],
    "Feature Importance": ["feature importance", "importance"],
    "Actual vs Predicted Load": ["actual", "predicted"],
}

IMAGE_CONCEPT_RULES = [
    ("actual_vs_predicted", ["Actual vs Predicted Load", "Forecast Accuracy"]),
    ("avg_rmse", ["RMSE", "Model Comparison"]),
    ("rmse_comparison", ["RMSE", "Model Comparison"]),
    ("mape_comparison", ["MAPE", "Model Comparison"]),
    ("residual_histogram", ["Residual Analysis", "Error Distribution"]),
    ("residual_plot", ["Residual Analysis", "Forecast Accuracy"]),
    ("rf_feature_importance", ["Random Forest Regressor", "Feature Importance"]),
    ("xgb_feature_importance", ["XGBoost Regressor", "Feature Importance"]),
    ("hourly_average_load", ["Hourly Energy Consumption Data", "Calendar Features"]),
    ("weekday_average_load", ["Hourly Energy Consumption Data", "Calendar Features"]),
    ("monthly_average_load", ["Hourly Energy Consumption Data", "Calendar Features"]),
    ("energy_consumption_trend", ["Hourly Energy Consumption Data", "Time Series Trend"]),
    ("model_comparison", ["Model Comparison", "RMSE"]),
    ("rmse_gap", ["RMSE Gap", "Generalization Gap"]),
    ("rmse_vs_feature_count", ["Feature Engineering", "RMSE"]),
    ("rmse_vs_split", ["Train Test Split", "RMSE"]),
    ("rmse_vs_trees", ["Random Forest Regressor", "RMSE"]),
    ("split_70_30", ["Train Test Split", "70-30 Split"]),
    ("split_80_19", ["Train Test Split", "80-20 Split"]),
    ("split_90_9", ["Train Test Split", "90-10 Split"]),
    ("xgb_avg_rmse", ["XGBoost Regressor", "RMSE"]),
]


def rel(path: Path | str) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return p.as_posix()


def slug(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_") or "node"


nodes: dict[str, dict] = {}
edges: dict[tuple[str, str, str, str], dict] = {}
hyperedges: list[dict] = []


def add_node(
    node_id: str,
    label: str,
    file_type: str,
    source_file: str,
    *,
    source_location: str = "",
    description: str = "",
) -> str:
    existing = nodes.get(node_id, {})
    data = {
        "id": node_id,
        "label": label,
        "file_type": file_type,
        "source_file": source_file,
    }
    if source_location:
        data["source_location"] = source_location
    if description:
        data["description"] = description
    existing.update(data)
    nodes[node_id] = existing
    return node_id


def concept(label: str, source_file: str = "", *, description: str = "") -> str:
    return add_node(
        f"concept:{slug(label)}",
        label,
        "document",
        source_file,
        description=description,
    )


def file_node(path: Path | str, file_type: str, *, label: str | None = None, description: str = "") -> str:
    path_s = rel(path)
    return add_node(
        f"file:{slug(path_s)}",
        label or Path(path_s).name,
        file_type,
        path_s,
        description=description,
    )


def add_edge(
    source: str,
    target: str,
    relation: str,
    confidence: str,
    source_file: str,
    *,
    confidence_score: float | None = None,
    note: str = "",
) -> None:
    if source == target:
        return
    key = (source, target, relation, source_file)
    edge = {
        "source": source,
        "target": target,
        "relation": relation,
        "confidence": confidence,
        "source_file": source_file,
    }
    if confidence_score is not None:
        edge["confidence_score"] = confidence_score
    if note:
        edge["note"] = note
    edges[key] = edge


def source_to_text(source) -> str:
    if isinstance(source, list):
        return "".join(source)
    return source or ""


def sanitize_notebook_code(code: str) -> str:
    cleaned: list[str] = []
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!", "?")) or stripped.startswith("pip "):
            cleaned.append("# " + line)
        else:
            cleaned.append(line)
    return "\n".join(cleaned) + "\n"


def export_notebooks() -> list[dict]:
    NOTEBOOK_CODE_DIR.mkdir(parents=True, exist_ok=True)
    exported: list[dict] = []
    for nb_path in sorted(ROOT.glob("*.ipynb")):
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        code_cells: list[str] = []
        all_text: list[str] = []
        for i, cell in enumerate(nb.get("cells", []), 1):
            src = source_to_text(cell.get("source"))
            if not src.strip():
                continue
            all_text.append(src)
            if cell.get("cell_type") == "code":
                code_cells.append(f"# %% notebook cell {i}\n{sanitize_notebook_code(src)}")
        py_path = NOTEBOOK_CODE_DIR / f"{nb_path.stem}.py"
        py_path.write_text("\n".join(code_cells), encoding="utf-8")
        exported.append(
            {
                "notebook": nb_path,
                "sidecar": py_path,
                "text": "\n".join(all_text),
                "code": "\n".join(code_cells),
                "code_cells": len(code_cells),
            }
        )
    return exported


def docx_text(path: Path) -> str:
    paras: list[str] = []
    try:
        with zipfile.ZipFile(path) as zf:
            xml = zf.read("word/document.xml")
    except Exception:
        return ""
    root = ET.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for para in root.findall(".//w:p", ns):
        bits = [t.text or "" for t in para.findall(".//w:t", ns)]
        text = "".join(bits).strip()
        if text:
            paras.append(text)
    return "\n\n".join(paras)


def strip_html(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?is)</p>|</h[1-6]>|</tr>", "\n", raw)
    raw = re.sub(r"(?is)<[^>]+>", " ", raw)
    return html.unescape(re.sub(r"[ \t]+", " ", raw))


def pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return ""


def convert_reports() -> list[dict]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    converted: list[dict] = []
    report_paths = sorted((ROOT / "Report").glob("*.docx")) + sorted((ROOT / "Report").glob("*.html"))
    report_paths += sorted((ROOT / "Report").glob("*.pdf"))
    for path in report_paths:
        if path.name.startswith("__review_fix") or path.suffix == ".bak":
            continue
        if path.suffix.lower() == ".docx":
            text = docx_text(path)
        elif path.suffix.lower() == ".html":
            text = strip_html(path)
        elif path.suffix.lower() == ".pdf":
            text = pdf_text(path)
        else:
            text = ""
        if not text.strip():
            continue
        out = DOCS_DIR / f"{path.stem}.md"
        out.write_text(f"<!-- converted from {rel(path)} -->\n\n{text}", encoding="utf-8")
        converted.append({"source": path, "converted": out, "text": text})
    return converted


def parse_imports(code: str) -> list[str]:
    found: set[str] = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return sorted(set(re.findall(r"^(?:from|import)\s+([A-Za-z_][\w.]*)", code, re.M)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return sorted(found)


def csv_summary(path: Path) -> tuple[list[str], int]:
    headers: list[str] = []
    count = 0
    try:
        with path.open(newline="", encoding="utf-8", errors="ignore") as handle:
            reader = csv.reader(handle)
            headers = next(reader, [])
            for count, _ in enumerate(reader, 1):
                pass
    except Exception:
        pass
    return headers, count


def add_keyword_edges(file_id: str, text: str, source_file: str, relation: str) -> None:
    lowered = text.lower()
    for label, keys in CONCEPT_KEYWORDS.items():
        if any(k.lower() in lowered for k in keys):
            cid = concept(label, source_file)
            add_edge(file_id, cid, relation, "EXTRACTED", source_file)


def parse_markdown_table(path: Path) -> list[dict[str, str]]:
    rows: list[list[str]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip().startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r"-+", c.replace(" ", "")) for c in cells):
                continue
            rows.append(cells)
    except Exception:
        return []
    if len(rows) < 2:
        return []
    header = rows[0]
    return [dict(zip(header, row)) for row in rows[1:] if len(row) == len(header)]


def label_communities(G, communities: dict[int, list[str]]) -> dict[int, str]:
    labels: dict[int, str] = {}
    for cid, node_ids in communities.items():
        text = " ".join(G.nodes[n].get("label", "") for n in node_ids).lower()
        if any(word in text for word in ["dataset", "aep", "pjme", "load", "hourly"]):
            labels[cid] = "Datasets and Load Zones"
        elif any(word in text for word in ["random forest", "xgboost", "linear regression", "model"]):
            labels[cid] = "Forecasting Models"
        elif any(word in text for word in ["rmse", "mape", "residual", "actual", "predicted"]):
            labels[cid] = "Evaluation Metrics and Results"
        elif any(word in text for word in ["notebook", "draft", "production", "code"]):
            labels[cid] = "Notebook Code Workflow"
        elif any(word in text for word in ["report", "documentation", "college"]):
            labels[cid] = "Report Documentation"
        elif any(word in text for word in ["feature", "lag", "rolling", "calendar"]):
            labels[cid] = "Feature Engineering"
        else:
            labels[cid] = f"Community {cid}"
    seen: Counter[str] = Counter()
    unique: dict[int, str] = {}
    for cid, label in labels.items():
        seen[label] += 1
        unique[cid] = label if seen[label] == 1 else f"{label} {seen[label]}"
    return unique


def main() -> None:
    OUT.mkdir(exist_ok=True)
    stray_cache_root = NOTEBOOK_CODE_DIR / "graphify-out"
    if stray_cache_root.exists():
        resolved = stray_cache_root.resolve()
        if OUT.resolve() in resolved.parents:
            try:
                shutil.rmtree(stray_cache_root)
            except PermissionError:
                pass

    project_id = concept(PROJECT, ".", description="Mini project corpus for load forecasting.")

    core_concepts = [
        "Data Ingestion",
        "Feature Engineering",
        "Model Training",
        "Model Comparison",
        "Forecast Accuracy",
        "Time Series Trend",
        "Error Distribution",
        "RMSE Gap",
        "Generalization Gap",
        "Best Model by RMSE",
    ]
    for label in core_concepts:
        cid = concept(label, ".")
        add_edge(project_id, cid, "has_component", "INFERRED", ".", confidence_score=0.85)

    notebooks = export_notebooks()
    for item in notebooks:
        nb_path = item["notebook"]
        nb_id = file_node(
            nb_path,
            "code",
            label=nb_path.name,
            description=f"Notebook with {item['code_cells']} code cells; sidecar exported to {rel(item['sidecar'])}.",
        )
        add_edge(project_id, nb_id, "contains", "EXTRACTED", rel(nb_path))
        sidecar_id = file_node(item["sidecar"], "code", label=item["sidecar"].name)
        add_edge(nb_id, sidecar_id, "exported_as", "EXTRACTED", rel(item["sidecar"]))
        add_keyword_edges(nb_id, item["text"], rel(nb_path), "uses")
        for imported in parse_imports(item["code"]):
            lib_id = concept(f"Python library: {imported}", rel(nb_path))
            add_edge(nb_id, lib_id, "imports", "EXTRACTED", rel(nb_path))

    data_root = ROOT / "Dataset"
    for path in sorted(data_root.glob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".csv", ".paruqet", ".parquet"}:
            continue
        headers, rows = csv_summary(path) if path.suffix.lower() == ".csv" else ([], 0)
        desc = f"Dataset artifact; rows={rows:,}; columns={', '.join(headers[:6])}" if headers else "Dataset artifact."
        did = file_node(path, "document", label=path.name, description=desc)
        add_edge(project_id, did, "uses_dataset", "EXTRACTED", rel(path))
        hourly = concept("Hourly Energy Consumption Data", rel(path))
        add_edge(did, hourly, "contains", "EXTRACTED", rel(path))
        zone = path.stem.replace("_hourly", "").replace("_est", "").upper()
        if zone:
            zid = concept(f"Load Zone: {zone}", rel(path))
            add_edge(did, zid, "measures", "EXTRACTED", rel(path))
        for item in notebooks:
            text = item["text"].lower()
            if path.name.lower() in text or path.stem.lower() in text:
                nb_id = f"file:{slug(rel(item['notebook']))}"
                add_edge(nb_id, did, "reads", "EXTRACTED", rel(item["notebook"]))

    reports = convert_reports()
    for item in reports:
        source = item["source"]
        rid = file_node(source, "document", label=source.name, description=f"Converted text sidecar: {rel(item['converted'])}.")
        add_edge(project_id, rid, "documents", "EXTRACTED", rel(source))
        add_keyword_edges(rid, item["text"], rel(source), "discusses")

    converted_dir = OUT / "converted"
    spreadsheet_rows: dict[str, list[dict[str, str]]] = {}
    for md_path in sorted(converted_dir.glob("*.md")) if converted_dir.exists() else []:
        sid = file_node(md_path, "document", label=md_path.name)
        add_edge(project_id, sid, "contains_result_table", "EXTRACTED", rel(md_path))
        text = md_path.read_text(encoding="utf-8", errors="ignore")
        add_keyword_edges(sid, text, rel(md_path), "summarizes")
        rows = parse_markdown_table(md_path)
        spreadsheet_rows[md_path.name] = rows
        for row in rows:
            model = row.get("Model") or ("XGBoost" if "Feature_Set" in row else "")
            if model:
                mid = concept(f"{model} Model", rel(md_path))
                add_edge(sid, mid, "reports_model", "EXTRACTED", rel(md_path))
            split = row.get("Split")
            if split:
                split_id = concept(f"{split} Split", rel(md_path))
                add_edge(sid, split_id, "reports_split", "EXTRACTED", rel(md_path))
            feature_set = row.get("Feature_Set")
            if feature_set:
                fs_id = concept(f"XGBoost {feature_set}", rel(md_path))
                add_edge(sid, fs_id, "reports_feature_set", "EXTRACTED", rel(md_path))

    final_rows = []
    for name, rows in spreadsheet_rows.items():
        if name.startswith("final_comparison"):
            final_rows.extend(rows)
    if final_rows:
        by_model: dict[str, list[float]] = defaultdict(list)
        for row in final_rows:
            try:
                by_model[row["Model"]].append(float(row["RMSE"]))
            except Exception:
                pass
        if by_model:
            avg_rmse = {m: sum(vals) / len(vals) for m, vals in by_model.items() if vals}
            best_model = min(avg_rmse, key=avg_rmse.get)
            best_id = concept("Best Model by RMSE", "graphify-out/converted/final_comparison_0c8ed303.md")
            model_id = concept(f"{best_model} Model", "graphify-out/converted/final_comparison_0c8ed303.md")
            add_edge(
                model_id,
                best_id,
                "achieves",
                "EXTRACTED",
                "graphify-out/converted/final_comparison_0c8ed303.md",
                note=f"Average RMSE {avg_rmse[best_model]:.2f}",
            )
            for other in avg_rmse:
                if other != best_model:
                    add_edge(
                        model_id,
                        concept(f"{other} Model", "graphify-out/converted/final_comparison_0c8ed303.md"),
                        "outperforms_by_lower_rmse",
                        "EXTRACTED",
                        "graphify-out/converted/final_comparison_0c8ed303.md",
                    )

    for image_root in [ROOT / "Final_Result", ROOT / "Result", ROOT / "Result_XGB"]:
        for path in sorted(image_root.glob("*.png")) if image_root.exists() else []:
            iid = file_node(path, "image", label=path.name)
            add_edge(project_id, iid, "has_visual_artifact", "EXTRACTED", rel(path))
            lower = path.stem.lower()
            matched = False
            for pattern, labels in IMAGE_CONCEPT_RULES:
                if pattern in lower:
                    matched = True
                    for label in labels:
                        cid = concept(label, rel(path))
                        add_edge(iid, cid, "visualizes", "EXTRACTED", rel(path))
            if not matched:
                add_edge(iid, concept("Model Result Visualization", rel(path)), "visualizes", "INFERRED", rel(path), confidence_score=0.7)

    # Add cross-cutting semantic links that are explicit in the project artifacts.
    add_edge(concept("Lag Features", "."), concept("Feature Engineering", "."), "is_part_of", "EXTRACTED", ".")
    add_edge(concept("Rolling Features", "."), concept("Feature Engineering", "."), "is_part_of", "EXTRACTED", ".")
    add_edge(concept("Calendar Features", "."), concept("Feature Engineering", "."), "is_part_of", "EXTRACTED", ".")
    add_edge(concept("RMSE", "."), concept("Forecast Accuracy", "."), "measures", "EXTRACTED", ".")
    add_edge(concept("MAPE", "."), concept("Forecast Accuracy", "."), "measures", "EXTRACTED", ".")
    add_edge(concept("Residual Analysis", "."), concept("Error Distribution", "."), "analyzes", "EXTRACTED", ".")
    add_edge(concept("XGBoost Regressor", "."), concept("XGBoost Model", "."), "implements", "INFERRED", ".", confidence_score=0.9)
    add_edge(concept("Random Forest Regressor", "."), concept("Random Forest Model", "."), "implements", "INFERRED", ".", confidence_score=0.9)
    add_edge(concept("Linear Regression", "."), concept("Linear Regression Model", "."), "implements", "INFERRED", ".", confidence_score=0.9)

    hyperedges.extend(
        [
            {
                "id": "hyperedge:model_comparison",
                "label": "Model Comparison Workflow",
                "nodes": [
                    "Random Forest Model",
                    "XGBoost Model",
                    "Linear Regression Model",
                    "RMSE",
                    "MAPE",
                ],
                "confidence": "EXTRACTED",
                "confidence_score": 0.95,
            },
            {
                "id": "hyperedge:feature_engineering",
                "label": "Time Series Feature Engineering",
                "nodes": [
                    "Lag Features",
                    "Rolling Features",
                    "Calendar Features",
                    "Hourly Energy Consumption Data",
                ],
                "confidence": "EXTRACTED",
                "confidence_score": 0.9,
            },
            {
                "id": "hyperedge:evaluation_artifacts",
                "label": "Evaluation Artifact Set",
                "nodes": [
                    "Actual vs Predicted Load",
                    "Residual Analysis",
                    "RMSE",
                    "MAPE",
                    "Feature Importance",
                ],
                "confidence": "EXTRACTED",
                "confidence_score": 0.9,
            },
        ]
    )

    code_files = sorted(NOTEBOOK_CODE_DIR.glob("*.py"))
    # Graphify's AST cache uses os.replace, which can be blocked by this Windows
    # sandbox. The generated sidecars are small, so no-cache extraction is fine.
    extract.__globals__["load_cached"] = lambda path, root=Path("."): None
    extract.__globals__["save_cached"] = lambda path, result, root=Path("."): None
    ast_result = extract(code_files) if code_files else {"nodes": [], "edges": [], "input_tokens": 0, "output_tokens": 0}
    (OUT / ".graphify_ast.json").write_text(json.dumps(ast_result, indent=2), encoding="utf-8")

    semantic_result = {
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "hyperedges": hyperedges,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    (OUT / ".graphify_semantic_new.json").write_text(json.dumps(semantic_result, indent=2), encoding="utf-8")

    combined = {
        "nodes": ast_result.get("nodes", []) + semantic_result["nodes"],
        "edges": ast_result.get("edges", []) + semantic_result["edges"],
        "hyperedges": semantic_result["hyperedges"],
        "input_tokens": ast_result.get("input_tokens", 0),
        "output_tokens": ast_result.get("output_tokens", 0),
    }
    (OUT / "extraction.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    detection = {
        "files": {
            "code": [rel(x["sidecar"]) for x in notebooks],
            "document": [rel(x["converted"]) for x in reports] + [rel(p) for p in converted_dir.glob("*.md")] if converted_dir.exists() else [rel(x["converted"]) for x in reports],
            "paper": [rel(p) for p in (ROOT / "Report").glob("*.pdf")],
            "image": [rel(p) for root in [ROOT / "Final_Result", ROOT / "Result", ROOT / "Result_XGB"] for p in root.glob("*.png")],
        },
        "total_files": len(notebooks) + len(reports) + len(list(converted_dir.glob("*.md")) if converted_dir.exists() else []) + len(list((ROOT / "Dataset").glob("*"))) + len([p for root in [ROOT / "Final_Result", ROOT / "Result", ROOT / "Result_XGB"] for p in root.glob("*.png")]),
        "total_words": sum(len(x["text"].split()) for x in reports) + sum(len(x["text"].split()) for x in notebooks),
        "warning": None,
    }
    (OUT / ".graphify_detect.json").write_text(json.dumps(detection, indent=2), encoding="utf-8")

    G = build_from_json(combined)
    communities = cluster(G)
    cohesion = score_all(G, communities)
    labels = label_communities(G, communities)
    gods = god_nodes(G)
    surprises = surprising_connections(G, communities)
    questions = suggest_questions(G, communities, labels)

    report = generate(
        G,
        communities,
        cohesion,
        labels,
        gods,
        surprises,
        detection,
        {"input": 0, "output": 0},
        str(ROOT),
        suggested_questions=questions,
    )
    (OUT / "GRAPH_REPORT.md").write_text(report, encoding="utf-8")
    to_json(G, communities, str(OUT / "graph.json"))
    to_html(G, communities, str(OUT / "graph.html"), labels)
    to_obsidian(G, communities, str(OUT / "wiki"), labels, cohesion)

    summary = {
        "notebooks_exported": len(notebooks),
        "reports_converted": len(reports),
        "code_sidecars": len(code_files),
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "communities": len(communities),
        "outputs": {
            "graph_json": rel(OUT / "graph.json"),
            "graph_html": rel(OUT / "graph.html"),
            "report": rel(OUT / "GRAPH_REPORT.md"),
            "wiki": rel(OUT / "wiki"),
        },
    }
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"graphify project build failed: {exc}", file=sys.stderr)
        raise
