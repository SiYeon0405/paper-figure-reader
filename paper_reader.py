"""Single-file local PDF figure reader. Run with Python 3.10+."""
import base64
import json
import logging
import os
import re
from http.client import HTTPException as HTTPClientError, IncompleteRead
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pymupdf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, ValidationError

app = FastAPI()
logger = logging.getLogger("uvicorn.error")
MODEL = os.environ.get("PAPER_MODEL", "").strip()
LM_STUDIO_URL = "http://127.0.0.1:1234/v1"
MAX_BYTES = 20 * 1024 * 1024


class Step(BaseModel):
    title: str
    explanation: str
    cells: list[int] = Field(max_length=9)
    evidence_ids: list[int] = Field(max_length=4)
    uncertainty: str


class DiagramFlow(BaseModel):
    paths: list[list[str]] | None = None
    merge_point: str | None = None
    merge_operation: str | None = None
    post_merge_operations: list[str] | None = None


class Analysis(BaseModel):
    is_structural_diagram: bool
    diagram_flow: DiagramFlow | None = None
    steps: list[Step] = Field(min_length=3, max_length=3)


class GraphCurve(BaseModel):
    style: str
    model: str | None
    error_kind: str | None


class GraphOrdering(BaseModel):
    iteration: Literal["early", "middle", "late", "throughout"]
    higher_curve: int
    lower_curve: int


class GraphObservation(BaseModel):
    x_axis: str | None
    y_axis: str | None
    curves: list[GraphCurve]
    orderings: list[GraphOrdering]


class GraphRetryOrdering(BaseModel):
    tick: str | None
    error_kind: str | None
    higher_curve: int
    lower_curve: int


class GraphRetryPanel(GraphObservation):
    position: Literal["left", "center", "right"]
    orderings: list[GraphRetryOrdering] = Field(max_length=1)


class GraphRetry(BaseModel):
    panels: list[GraphRetryPanel]


class ComparisonPanel(Step):
    position: Literal["left", "center", "right"]
    graph: GraphObservation | None = None


class Comparison(BaseModel):
    panels: list[ComparisonPanel]
    common: str | None = None
    differences: str | None = None


class TranslatedStep(BaseModel):
    title: str
    explanation: str
    uncertainty: str


class Translation(BaseModel):
    steps: list[TranslatedStep] = Field(min_length=3, max_length=3)


def display_steps(analysis):
    diagram_titles = ("구성", "흐름", "출력")
    for index, step in enumerate(analysis.steps):
        explanation = step.explanation
        if analysis.is_structural_diagram and index in (1, 2):
            explanation = diagram_explanation(analysis.diagram_flow, index)
        text = {
            field: re.sub(
                r"(^\s*|(?<=[.!?])\s+)(?:도图为|도圖為)\s*",
                r"\1이 그림은 ",
                explanation if field == "explanation" else getattr(step, field),
            ).replace("무게 층", "가중치 층").replace("도图", "그림").replace("도圖", "그림")
            for field in ("title", "explanation", "uncertainty")
        }
        if analysis.is_structural_diagram:
            text["title"] = diagram_titles[index]
        yield step.model_copy(update=text)


def diagram_operation(label):
    text = (label or "").strip()
    key = text.casefold()
    if key in ("", "확인 필요", "미확인", "unknown", "unclear", "unconfirmed"):
        return ""
    return {"+": "덧셈", "addition": "덧셈", "덧셈": "덧셈", "relu": "ReLU"}.get(key, text)


def diagram_explanation(flow, index):
    if flow is None:
        return ("경로 연산 순서 확인 필요" if index == 1 else
                "합류 지점 확인 필요 → 합류 연산 확인 필요 → 합류 후 연산 확인 필요")
    paths = flow.paths or []
    merge = diagram_operation(flow.merge_operation)
    following = flow.post_merge_operations
    suffix = [merge, *(diagram_operation(item) for item in (following or []))]
    detected_paths = []
    for path in paths:
        if (following and all(suffix) and len(path) > len(suffix)
                and [diagram_operation(item) for item in path[-len(suffix):]] == suffix):
            path = path[:-len(suffix)]
        detected_paths.append(path)
    has_inline_bypass = any(
        len(path) >= 3 and re.fullmatch(
            r"identity(?:[ -](?:path|shortcut|mapping|connection))?"
            r"|(?:shortcut|skip|bypass)(?:[ -](?:path|connection))?"
            r"|(?:입력을 그대로 전달하는 )?(?:지름길|우회)(?:\s*(?:경로|연결))?",
            path[-1].strip(), re.IGNORECASE,
        )
        for path in detected_paths
    )
    known_paths = sum(any(diagram_operation(item) for item in path) for path in detected_paths)
    warning = " · 분기·합류 경로 확인 필요" if (merge and known_paths < 2) or has_inline_bypass else ""
    if index == 1:
        if not known_paths:
            return "경로 연산 순서 확인 필요" + warning
        rendered_paths = [
            " → ".join(item.strip() or "경로 연산 확인 필요" for item in path)
            if path else "경로 연산 순서 확인 필요"
            for path in detected_paths
        ]
        return "감지된 경로: " + " / ".join(rendered_paths) + warning

    details = [merge or "합류 연산 확인 필요"]
    if following is None or (not following and not merge):
        details.append("합류 후 연산 확인 필요")
    elif not following:
        has_operation_after_merge = False
        for path in paths:
            operations = [operation for label in path if (operation := diagram_operation(label))]
            if merge in operations[:-1]:
                has_operation_after_merge = True
                break
        details.append("합류 후 연산 확인 필요" if has_operation_after_merge else "합류 후 연산 없음")
    else:
        details.extend(item or "합류 후 연산 확인 필요" for item in suffix[1:])
    return " → ".join(details) + warning


def open_pdf(upload):
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "PDF는 20MB까지 열 수 있어요.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "PDF 파일을 선택해 주세요.")
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError) as error:
        raise HTTPException(400, "PDF를 열 수 없어요.") from error
    if document.needs_pass or not len(document):
        document.close()
        raise HTTPException(400, "암호가 없고 페이지가 있는 PDF를 선택해 주세요.")
    return document


def select_page(document, page):
    if not 1 <= page <= len(document):
        raise HTTPException(400, "페이지 번호를 확인해 주세요.")
    return document[page - 1]


@app.post("/page")
def render_page(file: UploadFile = File(), page: int = Form()):
    with open_pdf(file) as document:
        selected = select_page(document, page)
        scale = min(2, 1500 / max(selected.rect.width, selected.rect.height))
        image = selected.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return Response(image.tobytes("png"), media_type="image/png",
                        headers={"X-Pages": str(len(document))})


def select_evidence(blocks, clip):
    caption = re.compile(r"^(?:figure|fig\.?)\s+(\d+[a-z]?)\s*[.:](?!\d)", re.I)
    nearby = []
    body = []
    figure_numbers = set()
    for x0, y0, x1, y1, text, _, block_type in blocks:
        if block_type != 0 or not text.strip():
            continue
        compact_text = " ".join(text.split())
        dx = max(clip.x0 - x1, x0 - clip.x1, 0)
        dy = max(clip.y0 - y1, y0 - clip.y1, 0)
        if min(dx, dy) == 0 and max(dx, dy) <= 18:
            nearby.append((dx + dy, compact_text[:240]))
        match = caption.match(compact_text)
        if match:
            if max(clip.x0, x0) < min(clip.x1, x1) and max(clip.y0, y0) < min(clip.y1, y1):
                figure_numbers.add(match[1].lower())
        else:
            body.append((dx + dy, text))

    nearby.sort(key=lambda block: block[0])
    evidence = {i: text for i, (_, text) in enumerate(nearby[:3], 1)}
    related = {}
    if len(figure_numbers) == 1:
        number = figure_numbers.pop()
        reference = re.compile(r"\b(?:figure|fig\.?)\s+(\d+[a-z]?)\b(?!\.\d)", re.I)
        for _, text in sorted(body, key=lambda block: block[0]):
            paragraphs = re.split(r"\n[ \t]*\n|\n(?=[ \t]*\d+(?:\.\d+)*\.?[ \t]+[A-Z])", text)
            passage = None
            for paragraph in paragraphs:
                sentences = re.split(r"(?<!\bfig\.)(?<=[.!?])\s+(?=[A-Za-z])",
                                     " ".join(paragraph.split()), flags=re.I)
                mentions = [{match.lower() for match in reference.findall(sentence)}
                            for sentence in sentences]
                for index, sentence in enumerate(sentences):
                    if len(sentence) > 420 or mentions[index] != {number}:
                        continue
                    excerpt = [sentence]
                    for following in range(index + 1, min(index + 3, len(sentences))):
                        if mentions[following] - {number} or re.match(
                                r"(?:Section\s+\d|\d+(?:\.\d+)+\.?\s+[A-Z])", sentences[following]):
                            break
                        excerpt.append(sentences[following])
                    passage = " ".join(excerpt)
                    break
                if passage:
                    break
            if passage:
                evidence_id = next((i for i, text in evidence.items() if text == passage), len(evidence) + 1)
                evidence[evidence_id] = passage
                related[evidence_id] = passage
                break
    return evidence, related


def comparison_text(value):
    text = (value or "").strip()
    return "" if text.rstrip(".").casefold() in ("empty", "none", "null", "n/a", "없음") else text


PANEL_NAMES = {"left": "왼쪽 패널", "center": "가운데 패널", "right": "오른쪽 패널"}


def diagram_numeric_claims(text):
    values = re.compile(r"\d+(?:\.\d+)?(?:\s*[×x]\s*\d+(?:\.\d+)?)*(?:\s*(?:-\s*d\b|차원|%))?",
                        re.IGNORECASE)
    roles = re.compile(r"입력|출력|커널|채널|층|\b(?:input|output|kernel|channels?|layers?)\b", re.IGNORECASE)
    role_names = {"입력": "input", "출력": "output", "커널": "kernel",
                  "채널": "channel", "channels": "channel", "층": "layer", "layers": "layer"}
    for clause in re.split(r"(?<!\d)[.!?]|[.!?](?!\d)|[,;\n]|\s*→\s*", text):
        numbers = list(values.finditer(clause))
        for index, number in enumerate(numbers):
            before = clause[numbers[index - 1].end() if index else 0:number.start()]
            after = clause[number.end():numbers[index + 1].start() if index + 1 < len(numbers) else len(clause)]
            following_role = roles.match(after.lstrip())
            preceding_roles = list(roles.finditer(before))
            role = following_role or (preceding_roles[-1] if preceding_roles else None)
            key = role.group().casefold() if role else ""
            value = re.sub(r"\s+", "", number.group().casefold()).replace("x", "×").replace("-d", "차원")
            yield role_names.get(key, key), value


def verify_diagram_common_numbers(result):
    common = comparison_text(result.common)
    if not re.search(r"\d", common):
        return result
    evidence = []
    for panel in result.panels:
        description = panel.explanation
        if re.match(r"^\s*(?:공통|차이)\s*[:：]", description):
            parts = re.split(r"(?:개별 경로|패널 설명)\s*[:：]", description, maxsplit=1)
            description = parts[1] if len(parts) == 2 else ""
        evidence.append(list(diagram_numeric_claims(description)))
    clauses = re.split(r"(?<=[.!?])\s+|[,;\n]+\s*|\s+(?:그리고|또한)\s+", common)
    verified = []
    for clause in clauses:
        claims = list(diagram_numeric_claims(clause))
        if all(
            all(
                {observed for observed_role, observed in panel_values
                 if not role or observed_role == role} == {value}
                for panel_values in evidence
            )
            for role, value in claims
        ):
            verified.append(clause.strip())
    return result.model_copy(update={"common": " ".join(verified)})


def assemble_comparison_diagrams(result):
    if result.common or result.differences or len(result.panels) != 2:
        return result

    pattern = re.compile(
        r"^\s*공통\s*[:：]\s*(?P<common>.+?)\s*차이\s*[:：]\s*(?P<differences>.+?)"
        r"(?:\s*(?:개별 경로|패널 설명)\s*[:：]\s*(?P<description>.*))?\s*$",
        re.DOTALL,
    )
    matches = [pattern.fullmatch(panel.explanation) for panel in result.panels]
    if not all(matches):
        return result
    summaries = [tuple(" ".join(match[field].split()) for field in ("common", "differences"))
                 for match in matches]
    if summaries[0] != summaries[1] or not all(summaries[0]):
        return result

    panels = []
    for panel, match in zip(result.panels, matches):
        description = comparison_text(match["description"])
        if not description or description.rstrip(".").strip() in ("확인 필요", "개별 경로 확인 필요"):
            description = "개별 경로 확인 필요"
        uncertainty = panel.uncertainty
        if uncertainty.rstrip(".").strip() in ("확인 필요", "개별 경로 확인 필요"):
            if "확인 필요" not in description:
                description += f" · {uncertainty}"
            uncertainty = ""
        panels.append(panel.model_copy(update={"explanation": description, "uncertainty": uncertainty}))
    common, differences = summaries[0]
    return result.model_copy(update={"panels": panels, "common": common, "differences": differences})


def log_comparison_graph(attempt, position, field, value, reason=None):
    missing = value is None or value == [] or (isinstance(value, str) and not value.strip())
    status = "missing" if missing else "excluded" if reason else "accepted"
    logger.info("Comparison graph %s panel=%s field=%s raw=%r status=%s reason=%s",
                attempt, position, field, value, status, reason or "-")


def log_graph_json_fields(attempt, position, raw, graph):
    parsed = graph.model_dump() if graph is not None else {}
    graph_state = "omitted" if "graph" not in raw else "null" if raw["graph"] is None else "present"
    fields = raw.get("graph") or {}
    for field in ("x_axis", "y_axis", "curves", "orderings"):
        state = "omitted" if field not in fields else "null" if fields[field] is None else "present"
        if state == "present" and (field not in parsed or parsed[field] is None):
            state = "lost_after_parse"
        logger.info("Comparison graph JSON %s panel=%s graph=%s field=%s state=%s raw=%r parsed=%r",
                    attempt, position, graph_state, field, state, fields.get(field), parsed.get(field))


def log_rejected_comparison_graphs(attempt, panel_images, panels, reason):
    for position in panel_images:
        matches = [panel.get("graph") for panel in panels
                   if isinstance(panel, dict) and panel.get("position") == position]
        for graph in matches or [None]:
            if not isinstance(graph, dict):
                log_comparison_graph(attempt, position, "graph", graph, reason)
                graph = {}
            for field in ("x_axis", "y_axis", "curves", "orderings"):
                log_comparison_graph(attempt, position, field, graph.get(field), reason)


def describe_comparison_graph(graph, *, debug=None):
    unknown = "확인 필요"
    iteration_labels = {"early": "초반", "middle": "중반", "late": "후반", "throughout": "전체 구간"}
    if debug is not None:
        attempt, position, raw_graph = debug
        raw_graph = raw_graph or {}
    if graph is None:
        if debug is not None:
            for field in ("x_axis", "y_axis", "curves", "orderings"):
                log_comparison_graph(attempt, position, field, raw_graph.get(field))
        return "오류율 순서 확인 필요", unknown, unknown, [], {}

    x_axis = comparison_text(graph.x_axis) or unknown
    y_axis = comparison_text(graph.y_axis) or unknown
    curves = [(comparison_text(curve.style) or unknown,
               comparison_text(curve.model) or unknown,
               comparison_text(curve.error_kind) or unknown) for curve in graph.curves]
    legend_entries = [f"{style}({model}, {kind})" for style, model, kind in curves
                      if unknown not in (style, model, kind)]
    legend = ", ".join(legend_entries)
    if debug is not None:
        for field, label in (("x_axis", x_axis), ("y_axis", y_axis)):
            log_comparison_graph(attempt, position, field, raw_graph.get(field),
                                 "axis label is marked unconfirmed" if label == unknown else None)
        if not curves:
            log_comparison_graph(attempt, position, "curves", raw_graph.get("curves"))
        for index, curve in enumerate(curves):
            raw_curve = raw_graph["curves"][index]
            unreadable = [field for field, value in zip(("style", "model", "error_kind"), curve)
                          if value == unknown]
            reason = "unconfirmed legend fields: " + ", ".join(unreadable) if unreadable else None
            log_comparison_graph(attempt, position, f"curves[{index}]", raw_curve, reason)
            log_comparison_graph(attempt, position, f"curves[{index}].error_kind",
                                 raw_curve.get("error_kind"), reason)
        if not graph.orderings:
            log_comparison_graph(attempt, position, "orderings", raw_graph.get("orderings"))
    observations = []
    orders_by_condition = {}
    for index, order in enumerate(graph.orderings):
        indices = (order.higher_curve, order.lower_curve)
        reason = None
        if unknown in (x_axis, y_axis):
            reason = "unconfirmed axis: " + ", ".join(
                field for field, label in (("x_axis", x_axis), ("y_axis", y_axis)) if label == unknown)
        elif not all(0 <= curve_index < len(curves) for curve_index in indices):
            reason = f"curve index outside [0, {len(curves)})"
        else:
            higher, lower = (curves[curve_index] for curve_index in indices)
            if unknown in (*higher, *lower):
                reason = "referenced curve has an unconfirmed legend mapping"
            elif higher[1] == lower[1]:
                reason = "both curves refer to the same model"
            elif higher[2] != lower[2]:
                reason = f"error kinds differ: {higher[2]!r} vs {lower[2]!r}"
        uses_tick = isinstance(order, GraphRetryOrdering)
        if uses_tick and reason is None:
            tick = comparison_text(order.tick)
            error_kind = comparison_text(order.error_kind)
            if not re.search(r"\d", tick):
                reason = "comparison tick is missing or unreadable"
            elif error_kind != higher[2]:
                reason = "comparison error kind is missing or does not match the legend"
        if debug is not None:
            raw_order = raw_graph["orderings"][index]
            fields = ("tick", "error_kind") if uses_tick else ("iteration",)
            for field in (*fields, "higher_curve", "lower_curve"):
                log_comparison_graph(attempt, position, f"orderings[{index}].{field}",
                                     raw_order.get(field), reason)
        if reason:
            observations.append(unknown)
            continue
        time_label = f"x축 눈금 {tick}에서" if uses_tick else f"{iteration_labels[order.iteration]}의 같은 반복 시점에서"
        observation = (
            f"{time_label} "
            f"{higher[2]} 기준으로 {higher[1]} 곡선이 {lower[1]} 곡선보다 높음"
        )
        observations.append(observation)
        condition = (x_axis, y_axis, tick if uses_tick else order.iteration,
                     higher[2], frozenset((higher[1], lower[1])))
        orders_by_condition.setdefault(condition, set()).add(observation)
    ordering = ", ".join(dict.fromkeys(observations)) or unknown
    details = [f"{axis}축은 {label}" for axis, label in (("x", x_axis), ("y", y_axis))
               if label != unknown]
    if legend:
        details.append(f"곡선 대응은 {legend}")
    details.extend(dict.fromkeys(observation for observation in observations if observation != unknown))
    if not observations or unknown in observations:
        details.append("오류율 순서 확인 필요")
    uncertainty = (unknown if unknown in (x_axis, y_axis) or not legend
                   or len(legend_entries) < len(curves) or unknown in ordering else "")
    shared_items = [detail for detail in details[:2] if detail.startswith(("x축은 ", "y축은 "))]
    shared_items.extend(f"범례에서 {entry}" for entry in legend_entries)
    confirmed_orders = {condition: next(iter(labels)) for condition, labels in orders_by_condition.items()
                        if len(labels) == 1}
    return ". ".join(details) + ".", uncertainty, ordering, shared_items, confirmed_orders


def comparison_graph_summaries(panels, observations):
    shared_items = [items for _, _, _, items, _ in observations]
    common = ", ".join(item for item in dict.fromkeys(shared_items[0])
                       if all(item in items for items in shared_items[1:]))
    orders = [orders for _, _, _, _, orders in observations]
    differences = []
    for condition in orders[0]:
        if all(condition in panel_orders for panel_orders in orders[1:]):
            readings = [panel_orders[condition] for panel_orders in orders]
            if len(set(readings)) > 1:
                differences.append(" / ".join(
                    f"{PANEL_NAMES[panel.position]}은 {reading}"
                    for panel, reading in zip(panels, readings)
                ))
            else:
                shared_order = f"모든 패널에서 {readings[0]}"
                common = ", ".join(filter(None, (common, shared_order)))
                differences.append(f"{readings[0]}으로 모든 패널의 순서가 같음")
    return common or "확인 필요", ". ".join(differences) or "확인 필요"


def comparison_regions(coords, count):
    left, top, right, bottom = coords
    positions = ("left", "right") if count == 2 else ("left", "center", "right")
    edges = [left + (right - left) * i / count for i in range(count)] + [right]
    return {position: [edges[i], top, edges[i + 1], bottom]
            for i, position in enumerate(positions)}


def comparison_panel_titles(panels, captions):
    positions = [panel.position for panel in panels]
    markers = re.compile(r"\b(left|cent(?:er|re)|middle|right)\s*:\s*", re.I)
    caption_names = {position: set() for position in positions}
    for caption in captions.values():
        labels = list(markers.finditer(caption))
        for index, label in enumerate(labels):
            position = label[1].lower()
            if position in ("centre", "middle"):
                position = "center"
            end = labels[index + 1].start() if index + 1 < len(labels) else len(caption)
            clause = re.split(r"[,;!?]|\.(?!\d)", caption[label.end():end], maxsplit=1)[0]
            name = re.sub(r"^(?:an?|the)\s+", "", clause.strip(), flags=re.I)
            if position in caption_names and 0 < len(name.split()) <= 12:
                caption_names[position].add(name)

    titles = []
    for position, panel in zip(positions, panels):
        candidates = caption_names[position]
        title = next(iter(candidates)) if len(candidates) == 1 else comparison_text(panel.title)
        if (not title or title == "확인 필요"
                or re.match(r"^\d+\s*[x×]\s*\d+\b", title, re.I)
                or re.fullmatch(r"relu|conv(?:olution)?|addition|\+", title, re.I)):
            title = PANEL_NAMES[position]
        titles.append(title)
    return titles


def translate_card_text(steps, payload, url, headers, *, is_structural_diagram=False,
                        comparison=False):
    def needs_translation(step):
        fields = (step.title, step.explanation, step.uncertainty)
        return any(
            value.strip()
            and not any("\uac00" <= char <= "\ud7a3" for char in value)
            for value in fields
        )

    if not any(needs_translation(step) for step in steps):
        logger.info("Korean translation skipped: card text already passes the Korean check")
        return steps, "skipped"

    schema = Translation.model_json_schema()
    schema["properties"]["steps"].update(minItems=len(steps), maxItems=len(steps))
    translation_payload = {
        **payload,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "paper_translation", "schema": schema,
        }},
        "messages": [
            {"role": "system", "content": (
                "Translate all titles, explanations and uncertainty notes "
                "into natural Korean (\ud55c\uad6d\uc5b4). "
                "Use idiomatic Korean phrasing and trim redundant wording while "
                "preserving each card's distinct role, meaning, and visual evidence. "
                + ("Keep each explanation to exactly one sentence. "
                   if is_structural_diagram or comparison
                   else "Keep each explanation to one or two sentences. ")
                + "Use 지름길 연결 only when the source explanation says the path "
                "carries the input through unchanged. "
                "In a neural-network context, render identity path as "
                "‘입력을 그대로 전달하는 지름길’. "
                "Preserve technical names, symbols, and formulas exactly as written, "
                "including activation names and mathematical expressions. "
                "Preserve the order of operations, card order, and numbers. "
                "Keep empty uncertainty notes empty. "
                + ("Keep empty source fields empty. Preserve dimension notation such as 3×3 "
                   "and 1×1 and all channel counts exactly. " if comparison else "")
                + f"Return exactly {len(steps)} entries in the requested schema."
            )},
            {"role": "user", "content": json.dumps({"steps": [
                step.model_dump(include={"title", "explanation", "uncertainty"})
                for step in steps
            ]}, ensure_ascii=False)},
        ],
    }
    translation_request = Request(
        url, json.dumps(translation_payload).encode(), headers
    )
    logger.info("Korean translation request started")
    try:
        with urlopen(translation_request, timeout=180) as response:
            translated_choice = json.load(response)["choices"][0]
        finish_reason = translated_choice.get("finish_reason")
        if finish_reason == "length":
            logger.warning("Korean translation response truncated: finish_reason=length")
            return steps, "truncated"
        if finish_reason not in (None, "stop"):
            logger.warning("Korean translation stopped early: finish_reason=%r", finish_reason)
            return steps, "stopped_early"
        translated_steps = json.loads(translated_choice["message"]["content"])["steps"]
    except IncompleteRead:
        logger.warning("Korean translation response truncated: incomplete HTTP body")
        return steps, "truncated_http_body"
    except (OSError, HTTPClientError) as error:
        logger.warning("Korean translation request failed: %s", type(error).__name__)
        return steps, "request_failed"
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        logger.warning("Korean translation response format invalid: %s", type(error).__name__)
        return steps, "invalid_format"

    if not isinstance(translated_steps, list) or len(translated_steps) != len(steps):
        logger.warning("Korean translation response format invalid: expected one entry per card")
        return steps, "invalid_format"

    translated = []
    for card_number, (original_step, translated_data) in enumerate(
            zip(steps, translated_steps), start=1):
        if not isinstance(translated_data, dict):
            translated_data = {}
        updates = {}
        for field in ("title", "explanation", "uncertainty"):
            value = translated_data.get(field)
            if not isinstance(value, str):
                status = "kept original (invalid format)"
            elif comparison and not getattr(original_step, field).strip():
                status = "kept original (empty source)"
            elif not value.strip():
                status = "kept original (empty translation)"
            elif not any("가" <= char <= "힣" for char in value):
                status = "kept original (no Hangul)"
            else:
                updates[field] = value
                status = "applied"
            logger.info("Korean translation card %d field %s: %s", card_number, field, status)
        translated.append(original_step.model_copy(update=updates))
    return translated, "processed"


def analyze_image(image, evidence, retry_evidence, *, panel_images=None, render_graph_details=None):
    comparison = panel_images is not None
    diagram_instructions = (
        "For structural diagrams, fill diagram_flow before writing steps: list each path's "
        "operations in arrow order from the input up to the merge (or the output if no merge); "
        "record the merge point and operation; then list operations after the merge in order. "
        "Use Korean for descriptive labels while preserving visible symbols and formulas. "
        "Use empty merge fields when no merge is shown and an empty post_merge_operations list "
        "when no later operation is shown. Mark unclear connections or operations as 확인 필요 "
        "in diagram_flow and the relevant card. Base 흐름 on paths and 출력 on the merge "
        "followed by post_merge_operations, or on the path endpoint if there is no merge. "
        "For other images, omit diagram_flow or use null. "
    )
    prompt = (
        "Write all card titles and explanations in natural Korean (한국어로). "
        "Set is_structural_diagram to true only when the selected image shows how parts "
        "of a system or model are connected. Return exactly three cards, "
        "with exactly one sentence per explanation. "
        + diagram_instructions
        + "For a structural diagram, give each card one distinct role, in this order:\n"
        "1. 구성: describe only the visible elements and their labels.\n"
        "2. 흐름: describe only how each visible path proceeds from the input.\n"
        "3. 출력: describe only how the paths combine to produce the final result, "
        "or how the final result is produced if no merge is shown.\n"
        "Distinguish any labeled intermediate value, such as a sum, from the final "
        "output after the last activation when both are shown. "
        "Use 지름길 연결 only for a path visibly carrying the input through unchanged. "
        "For charts and tables, cover axes or columns, comparison, and result. "
        "Ground every explanation in visible labels, symbols, or connections in the selected "
        "image. Use relevant source text as supporting evidence and avoid inferring missing details. "
        "Follow arrow directions and explain the order of splits and merges. "
        "Do not guess unclear connections. "
        "Preserve technical names and formulas as shown. "
        "cells are image grid positions 1-9, row by row from top left. "
        "Cite only evidence_ids from the supplied source text. Use empty lists when unsure. "
        "Use an empty uncertainty string unless something is unreadable.\n"
        + json.dumps(evidence, ensure_ascii=False)
    )
    if comparison:
        panel_count = len(panel_images)
        comparison_prompt = (
            f"Return exactly {panel_count} independent figure panels in the supplied image order. "
            "Set each panel's position to the identifier immediately before its image. "
            "Use only that image for its operations and legend. The captions are shared context. "
            "Return exactly one card per panel. Prefer the caption's left, center, or right "
            "panel name over an internal layer label. If the name is unreadable, use 왼쪽 패널, "
            "가운데 패널, or 오른쪽 패널 as appropriate. Describe the visible operation sequence "
            "across the whole panel as a short Korean sentence. Describe internal operations (such as convolution, ReLU, "
            "or addition) within their panel's card. Do not create cards for those operations. "
            "Write common and differences each as one short Korean sentence, comparing "
            "the panels' visible operation sequences beyond their first layers for architecture diagrams. "
            "Set graph to null for other figure types. For each line chart, fill graph even when "
            "unreadable. Record x_axis and y_axis separately in Korean. Keep iteration counts "
            "separate from model depth. In curves, map each visible color and stroke pattern to "
            "a model and an error_kind (such as 훈련 오차 or 검증 오차) using the legend and captions. "
            "Identify what color and stroke pattern each encode independently for that panel. "
            "Use null for unreadable axis labels, model names, and error kinds. "
            "In orderings, use zero-based indices into curves. Compare distinct models only at "
            "the same iteration and for the same error kind. Record higher_curve and lower_curve "
            "according to the y-axis scale and use the same early, middle, or late region across "
            "panels when readable. Use throughout only when the ordering holds across the plot. "
            "Include at most one comparison per error kind. Omit an ordering when its conditions "
            "or its direction cannot be read, and use 확인 필요 in uncertainty for missing readings. "
            "Never copy an ordering from another panel or give numerical error values or iteration estimates. "
            "For charts, leave explanation and differences empty and write common in Korean using "
            "only shared graph observations, or 확인 필요 if insufficient. "
            "Never connect paths between panels. Use only the selected image and supplied captions. "
            "Mark unreadable names, layer details, or numbers as 확인 필요. Use empty uncertainty when readable. "
            "Leave cells empty; highlighting is based on the supplied image position. Cite only supplied caption "
            "IDs in evidence_ids; leave lists empty when unsure.\n"
        )
        prompt = comparison_prompt + json.dumps(evidence, ensure_ascii=False)
    response_model = Comparison if comparison else Analysis
    content = [{"type": "text", "text": prompt}]
    images = panel_images.items() if comparison else [(None, image)]
    for position, data in images:
        if position is not None:
            content.append({"type": "text", "text": f"{position} ({PANEL_NAMES[position]})"})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
        }})
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("LM_STUDIO_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    try:
        model = MODEL
        if not model:
            request = Request(f"{LM_STUDIO_URL}/models", headers=headers)
            with urlopen(request, timeout=10) as response:
                model_ids = [item["id"] for item in json.load(response)["data"]
                             if "embed" not in item["id"].lower()]
            if len(model_ids) != 1:
                raise HTTPException(503, "LM Studio에서 이미지 지원 모델을 준비하고, "
                                    "PAPER_MODEL에 정확한 모델 ID를 지정해 주세요.")
            model = model_ids[0]
        payload = {
            "model": model,
            "stream": False,
            "temperature": 0,
            "max_tokens": 1600,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "paper_comparison" if comparison else "paper_analysis",
                "schema": response_model.model_json_schema(),
            }},
            "messages": [{"role": "user", "content": content}],
        }
        content = payload["messages"][0]["content"]
        supplied_evidence = evidence
        comparison_result = None
        graph_retry_positions = set()
        # The model can omit graph observations even for an error-rate plot.
        # Use explicit caption terms to recognize that case without using card prose.
        error_plot_caption = comparison and any(
            re.search(r"\b(?:training|validation|test) errors?\b", caption, re.I)
            and re.search(r"\b(?:curves?|plots?|iterations?|lines?|vs\.?)\b", caption, re.I)
            for caption in evidence.values()
        )
        for attempt in ("initial", "retry"):
            request = Request(f"{LM_STUDIO_URL}/chat/completions", json.dumps(payload).encode(), headers)
            if os.environ.get("PAPER_DEBUG_TRANSLATION") == "1":
                logger.info("Figure analysis %s supplied evidence: %s",
                            attempt, json.dumps(supplied_evidence, ensure_ascii=False))
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
            choice = result["choices"][0]
            finish_reason = choice.get("finish_reason")
            usage = result.get("usage") or {}
            logger.info(
                "Figure analysis %s: finish_reason=%s prompt_tokens=%s completion_tokens=%s total_tokens=%s",
                attempt, finish_reason, usage.get("prompt_tokens"),
                usage.get("completion_tokens"), usage.get("total_tokens"),
            )
            wrong_panels = False
            debug_graph = comparison and os.environ.get("PAPER_DEBUG_TRANSLATION") == "1"
            if debug_graph and finish_reason == "length":
                try:
                    partial = json.loads(choice["message"]["content"])
                    partial_panels = partial.get("panels", []) if isinstance(partial, dict) else []
                except (ValueError, TypeError, KeyError):
                    partial_panels = []
                log_rejected_comparison_graphs(
                    attempt, panel_images, partial_panels if isinstance(partial_panels, list) else [],
                    "model response truncated")
            if graph_retry_positions:
                if finish_reason == "length":
                    break
                try:
                    raw_retry = json.loads(choice["message"]["content"])
                    if debug_graph:
                        logger.info("Comparison graph %s original JSON: %s", attempt,
                                    choice["message"]["content"])
                    retry = GraphRetry.model_validate(raw_retry)
                except (ValueError, TypeError, KeyError) as error:
                    if debug_graph:
                        logger.info("Comparison graph retry rejected: %s", error)
                    break
                retry_by_position = {panel.position: panel for panel in retry.panels}
                if len(retry.panels) != panel_count or set(retry_by_position) != set(panel_images):
                    if debug_graph:
                        logger.info("Comparison graph retry rejected: unexpected panel positions %r",
                                    [panel.position for panel in retry.panels])
                    break

                graphs = {}
                raw_by_position = {panel["position"]: panel for panel in raw_retry["panels"]}
                for panel in comparison_result.panels:
                    raw = raw_by_position[panel.position]
                    observed = retry_by_position[panel.position]
                    if debug_graph:
                        log_graph_json_fields(attempt, panel.position, {"graph": raw}, observed)
                        describe_comparison_graph(observed, debug=(attempt, panel.position, raw))
                    previous = panel.graph
                    if previous is not None:
                        observed = observed.model_copy(update={
                            "x_axis": comparison_text(observed.x_axis) or previous.x_axis,
                            "y_axis": comparison_text(observed.y_axis) or previous.y_axis,
                            # Curve indices belong to the legend returned in the same response.
                            "curves": observed.curves or previous.curves,
                            "orderings": observed.orderings if observed.curves else [],
                        })
                    graphs[panel.position] = observed
                comparison_result = comparison_result.model_copy(update={
                    "panels": [panel.model_copy(update={"graph": graphs[panel.position]})
                               if panel.position in graphs else panel for panel in comparison_result.panels],
                })
                break
            if finish_reason != "length":
                if not comparison:
                    break
                if debug_graph:
                    logger.info("Comparison graph %s original JSON: %s", attempt,
                                choice["message"]["content"])
                try:
                    comparison_data = json.loads(choice["message"]["content"])
                    panels = comparison_data["panels"]
                except (ValueError, TypeError, KeyError):
                    if debug_graph:
                        log_rejected_comparison_graphs(attempt, panel_images, [],
                                                       "response has invalid JSON or no panels field")
                    raise
                positions = [panel.get("position") if isinstance(panel, dict) else None
                             for panel in panels] if isinstance(panels, list) else []
                wrong_panels = (len(positions) != panel_count
                                or any(positions.count(position) != 1 for position in panel_images))
                if debug_graph and wrong_panels:
                    log_rejected_comparison_graphs(
                        attempt, panel_images, panels if isinstance(panels, list) else [],
                        f"expected one panel per position, received {positions!r}")
                if not wrong_panels:
                    try:
                        result = Comparison.model_validate(comparison_data)
                    except ValidationError as error:
                        if debug_graph:
                            log_rejected_comparison_graphs(
                                attempt, panel_images, panels,
                                f"schema validation failed: {error.errors(include_input=False)}")
                        raise
                    if debug_graph:
                        raw_by_position = {panel["position"]: panel for panel in panels}
                        for panel in result.panels:
                            raw = raw_by_position[panel.position]
                            log_graph_json_fields(attempt, panel.position, raw, panel.graph)
                            describe_comparison_graph(
                                panel.graph, debug=(attempt, panel.position, raw.get("graph")))
                    panels_by_position = {panel.position: panel for panel in result.panels}
                    common = comparison_text(result.common)
                    differences = comparison_text(result.differences)
                    if comparison_result is not None:
                        if not error_plot_caption and all(
                            panel.graph is None
                            and comparison_text(panel.explanation) not in ("", "확인 필요", "개별 경로 확인 필요")
                            for panel in comparison_result.panels
                        ):
                            comparison_result = comparison_result.model_copy(update={
                                "common": comparison_result.common or common,
                                "differences": comparison_result.differences or differences,
                            })
                            break
                        common = common or comparison_result.common
                        differences = differences or comparison_result.differences
                    comparison_result = result.model_copy(update={"panels": [
                        panel.model_copy(update={
                            "evidence_ids": [i for i in panel.evidence_ids if i in supplied_evidence],
                            "uncertainty": comparison_text(panel.uncertainty),
                        })
                        for panel in (panels_by_position[position] for position in panel_images)
                    ], "common": common, "differences": differences})
                    titles = comparison_panel_titles(comparison_result.panels, supplied_evidence)
                    comparison_result = comparison_result.model_copy(update={"panels": [
                        panel.model_copy(update={"title": title})
                        for panel, title in zip(comparison_result.panels, titles)
                    ]})
                    if any(panel.graph is not None for panel in comparison_result.panels):
                        observations = [describe_comparison_graph(panel.graph)
                                        for panel in comparison_result.panels]
                        differences = " / ".join(
                            f"{PANEL_NAMES[panel.position]}은 {ordering}"
                            for panel, (_, _, ordering, _, _) in zip(comparison_result.panels, observations)
                        )
                        comparison_result = comparison_result.model_copy(update={
                            "panels": [panel.model_copy(update={
                                "explanation": explanation,
                                "uncertainty": uncertainty or ("확인 필요" if panel.uncertainty else ""),
                            }) for panel, (explanation, uncertainty, _, _, _) in
                                zip(comparison_result.panels, observations)],
                            "common": common or "확인 필요",
                            "differences": differences,
                        })
                    if attempt == "initial" and (
                        error_plot_caption or any(panel.graph is not None for panel in result.panels)
                    ):
                        graph_retry_positions = {
                            panel.position for panel in result.panels
                            if panel.graph is None or not comparison_text(panel.graph.x_axis)
                            or not comparison_text(panel.graph.y_axis)
                            or not panel.graph.curves or not panel.graph.orderings
                        }
                        if graph_retry_positions:
                            schema = GraphRetry.model_json_schema()
                            schema["properties"]["panels"].update(minItems=panel_count, maxItems=panel_count)
                            payload["response_format"]["json_schema"]["schema"] = schema
                            content[0]["text"] = (
                                "Read only the supplied line charts. Return one observation per panel and "
                                "copy its position identifier exactly. Use the full-panel image for axes "
                                "and the legend, and the magnified image of that same panel for checking "
                                "the tick and tracing both curves. Include x_axis, y_axis, curves, "
                                "and orderings for every position. Use Korean axis names. Use null for "
                                "unreadable axes and empty lists for unreadable legends or comparisons. "
                                "Use the legend and caption to map color, stroke pattern, and line "
                                "weight to their meanings. When the caption explicitly maps line weight "
                                "to error kind, use that mapping. A solid stroke alone does not identify "
                                "an error kind. Select one labeled x-axis tick late in training that is "
                                "clearly readable in every supplied panel. At that exact same tick, "
                                "compare two different models' curves of the same error kind, using the "
                                "same error kind across panels. Return at most one ordering per panel "
                                "with tick set to the actual printed x-axis tick label, including any "
                                "shared axis multiplier, and error_kind set to the confirmed kind as "
                                "written in curves. Use zero-based indices into that panel's "
                                "curves and assign higher_curve to the one above the other at that tick. "
                                "If no shared late tick can be read, leave all orderings empty. If either "
                                "curve's identity or their vertical order at that tick is unclear in a "
                                "panel, leave that panel's orderings empty. "
                                "Use no numerical estimates or prose summaries.\n"
                                + json.dumps(evidence, ensure_ascii=False)
                            )
                            # Retry comparisons must use an observed tick and error kind.
                            comparison_result = comparison_result.model_copy(update={
                                "panels": [panel.model_copy(update={
                                    "graph": panel.graph.model_copy(update={"orderings": []}),
                                }) if panel.graph is not None else panel
                                    for panel in comparison_result.panels],
                            })
                            if render_graph_details is not None:
                                for position, detail in render_graph_details().items():
                                    content.extend([
                                        {"type": "text", "text": f"Panel position: {position}, magnified late x-axis region"},
                                        {"type": "image_url", "image_url": {
                                            "url": "data:image/png;base64," + base64.b64encode(detail).decode("ascii"),
                                        }},
                                    ])
                            continue
                    if (comparison_result.common and comparison_result.differences) or attempt == "retry":
                        break
            if attempt == "retry":
                if comparison_result is not None:
                    break
                if wrong_panels:
                    raise HTTPException(502, "패널을 구분하지 못했어요")
                raise HTTPException(502, '모델 응답이 길어 설명이 중간에 잘렸어요.')
            supplied_evidence = evidence if comparison and finish_reason != "length" else retry_evidence
            if comparison:
                correction = ("The previous response had missing, extra, or duplicate positions. "
                              f"Return exactly one card for each: {', '.join(panel_images)}.\n"
                              if wrong_panels else "")
                if comparison_result is not None:
                    correction += ("The previous response omitted a comparison summary. Include both common "
                                   "and differences, using 확인 필요 wherever the image and supplied "
                                   "captions do not provide enough evidence.\n")
                content[0]["text"] = correction + comparison_prompt + json.dumps(supplied_evidence, ensure_ascii=False)
                continue
            content[0]["text"] = (
                "Return three Korean cards with one sentence each about the selected image. "
                "Set is_structural_diagram for diagrams of connected parts. "
                + diagram_instructions
                + "For such diagrams, cover 구성 (visible parts), 흐름 (each path from the input), 출력 (how paths "
                "combine or produce the result). Use 지름길 연결 only for paths carrying input unchanged. "
                "For charts or tables, cover axes or columns, comparison, result. "
                "Follow arrow directions and the order of splits and merges. "
                "Do not guess unclear connections. Distinguish a labeled intermediate value "
                "from the output after the final activation when shown. "
                "Preserve formulas. Grid cells 1–9 run row by row. "
                "Use an empty uncertainty string unless unreadable. "
                + ("Use the supplied text as supporting evidence and cite only its evidence IDs.\n"
                   + json.dumps(supplied_evidence, ensure_ascii=False)
                   if supplied_evidence else "Use only the selected image and leave evidence_ids empty.")
            )
        if comparison:
            has_graph = any(panel.graph is not None for panel in comparison_result.panels)
            summary = TranslatedStep(
                title=comparison_result.common,
                explanation="" if has_graph else comparison_result.differences,
                uncertainty="",
            )
            if graph_retry_positions:
                translated = [*comparison_result.panels, summary]
            else:
                translated, _ = translate_card_text([*comparison_result.panels, summary], payload,
                                                    request.full_url, headers, comparison=True)
            if has_graph or error_plot_caption:
                observations = [describe_comparison_graph(panel.graph) for panel in comparison_result.panels]
                common, differences = comparison_graph_summaries(comparison_result.panels, observations)
                return comparison_result.model_copy(update={
                    "panels": [original.model_copy(update={
                        "title": translated_panel.title,
                        "explanation": explanation,
                        "uncertainty": "" if "확인 필요" in explanation else uncertainty,
                    }) for original, translated_panel, (explanation, uncertainty, _, _, _)
                        in zip(comparison_result.panels, translated[:-1], observations)],
                    "common": common,
                    "differences": differences,
                })
            diagrams = assemble_comparison_diagrams(comparison_result.model_copy(update={
                "panels": [panel.model_copy(update={"uncertainty": comparison_text(panel.uncertainty)})
                           for panel in translated[:-1]],
                "common": translated[-1].title if summary.title else "",
                "differences": translated[-1].explanation if summary.explanation else "",
            }))
            return verify_diagram_common_numbers(diagrams)
        analysis = response_model.model_validate_json(choice["message"]["content"])
        if os.environ.get("PAPER_DEBUG_TRANSLATION") == "1":
            flow = analysis.diagram_flow
            logger.info("Figure analysis %s diagram_flow: %s", attempt, json.dumps(
                flow.model_dump() if flow is not None else None, ensure_ascii=False,
            ))
        analysis = analysis.model_copy(update={"steps": [
            step.model_copy(update={
                "evidence_ids": [i for i in step.evidence_ids if i in supplied_evidence],
            })
            for step in analysis.steps
        ]})
        if analysis.is_structural_diagram and analysis.diagram_flow is None:
            flow_payload = {
                **payload,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "diagram_flow", "schema": DiagramFlow.model_json_schema(),
                }},
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": (
                        "Return a single JSON object describing only the selected diagram's flow. "
                        "List each path's operations in arrow order from the input to the merge, "
                        "or to the output if no merge is shown. Record the merge point, merge "
                        "operation, and operations after the merge in order. Use null for any "
                        "field you cannot verify. Use empty merge strings only when there is no "
                        "merge, and an empty post_merge_operations list only when the image "
                        "confirms there is no operation after the merge. "
                        "Do not guess. Use Korean descriptive labels and preserve visible symbols "
                        "and formulas. Use only the image and this supporting evidence:\n"
                        + json.dumps(supplied_evidence, ensure_ascii=False)
                    )},
                    content[1],
                ]}],
            }
            flow_request = Request(request.full_url, json.dumps(flow_payload).encode(), headers)
            try:
                with urlopen(flow_request, timeout=180) as response:
                    flow_choice = json.load(response)["choices"][0]
                finish_reason = flow_choice.get("finish_reason")
                if finish_reason in (None, "stop"):
                    flow = DiagramFlow.model_validate_json(flow_choice["message"]["content"])
                    analysis = analysis.model_copy(update={"diagram_flow": flow})
                    if os.environ.get("PAPER_DEBUG_TRANSLATION") == "1":
                        logger.info("Figure analysis supplemental diagram_flow: %s",
                                    json.dumps(flow.model_dump(), ensure_ascii=False))
                else:
                    logger.warning("Diagram flow supplement stopped: finish_reason=%r", finish_reason)
            except (OSError, HTTPClientError, ValueError, LookupError, TypeError, AttributeError) as error:
                logger.warning("Diagram flow supplement failed: %s", type(error).__name__)

        def report_translation(final, status):
            if os.environ.get("PAPER_DEBUG_TRANSLATION") == "1":
                for number, (before, after) in enumerate(zip(analysis.steps, final.steps), 1):
                    logger.info(
                        "Translation debug generation=%s status=%s card=%d "
                        "explanation_changed=%s before=%r after=%r",
                        attempt, status, number, before.explanation != after.explanation,
                        before.explanation, after.explanation,
                    )
            return final

        steps, status = translate_card_text(analysis.steps, payload, request.full_url, headers,
                                            is_structural_diagram=analysis.is_structural_diagram)
        return report_translation(analysis.model_copy(update={"steps": steps}), status)
    except HTTPError as error:
        if error.code in (401, 403):
            message = "LM Studio API 인증을 확인해 주세요. LM_STUDIO_API_TOKEN을 설정할 수 있어요."
        else:
            message = f"LM Studio가 요청을 거절했어요 (HTTP {error.code}). 모델 ID와 이미지 입력 지원을 확인해 주세요."
        raise HTTPException(502, message) from error
    except (URLError, TimeoutError) as error:
        raise HTTPException(503, "LM Studio Developer 탭에서 로컬 서버와 1234 포트를 확인해 주세요.") from error
    except (ValidationError, ValueError, KeyError, TypeError) as error:
        raise HTTPException(502, "모델 응답을 읽지 못했어요. 영역을 좁혀 다시 시도해 주세요.") from error


@app.post("/analyze")
def analyze(file: UploadFile = File(), page: int = Form(), area: str = Form(),
            mode: Literal["standard", "comparison"] = Form("standard"),
            panel_count: int = Form(2)):
    if mode == "comparison" and panel_count not in (2, 3):
        raise HTTPException(422, "패널 수는 2개 또는 3개를 선택해 주세요.")
    try:
        coords = json.loads(area)
        if not (isinstance(coords, list) and len(coords) == 4
                and all(type(x) in (int, float) and 0 <= x <= 1 for x in coords)):
            raise ValueError
        left, top, right, bottom = coords
        if right - left < .01 or bottom - top < .01:
            raise ValueError
    except ValueError as error:
        raise HTTPException(400, "분석할 그림이나 표를 드래그해 주세요.") from error
    comparison = mode == "comparison"
    with open_pdf(file) as document:
        selected = select_page(document, page)
        bounds = selected.rect
        clip = pymupdf.Rect(left * bounds.width, top * bounds.height,
                            right * bounds.width, bottom * bounds.height)
        scale = min(4, 1600 / max(clip.width, clip.height))
        matrix = pymupdf.Matrix(scale, scale)
        image = None
        panel_images = None
        if mode == "comparison":
            regions = comparison_regions(coords, panel_count)
            panel_images = {
                position: selected.get_pixmap(
                    matrix=matrix,
                    clip=pymupdf.Rect(x0 * bounds.width, y0 * bounds.height,
                                     x1 * bounds.width, y1 * bounds.height),
                    alpha=False, annots=False,
                ).tobytes("png")
                for position, (x0, y0, x1, y1) in regions.items()
            }
        else:
            image = selected.get_pixmap(matrix=matrix, clip=clip, alpha=False, annots=False).tobytes("png")
        # Text blocks use unrotated coordinates.
        text_clip = clip * selected.derotation_matrix
        blocks = selected.get_text("blocks")
        if mode == "comparison":
            blocks = [block for block in blocks if block[6] == 0
                      and re.match(r"^\s*(?:figure|fig\.?)\s+\d+[a-z]?\s*[.:]", block[4], re.I)]
        evidence, retry_evidence = select_evidence(blocks, text_clip)
        def render_graph_details():
            # Keep the full height so the crop includes both the curves and the x-axis labels.
            detail_matrix = pymupdf.Matrix(2 * scale, 2 * scale)
            return {
                position: selected.get_pixmap(
                    matrix=detail_matrix,
                    clip=pymupdf.Rect((x0 + 0.4 * (x1 - x0)) * bounds.width, y0 * bounds.height,
                                     x1 * bounds.width, y1 * bounds.height),
                    alpha=False, annots=False,
                ).tobytes("png")
                for position, (x0, y0, x1, y1) in regions.items()
            }

        result = analyze_image(image, evidence, retry_evidence, panel_images=panel_images,
                               render_graph_details=render_graph_details if comparison else None)
    response = {"steps": [
        {"title": step.title, "explanation": step.explanation, "uncertainty": step.uncertainty,
         "cells": sorted({cell for cell in step.cells if 1 <= cell <= 9}),
         "sources": [evidence[i] for i in dict.fromkeys(step.evidence_ids) if i in evidence]}
        for step in (result.panels if comparison else display_steps(result))
    ]}
    if comparison:
        for card, panel in zip(response["steps"], result.panels):
            card["panel_bounds"] = regions[panel.position]
        response["comparison"] = {
            "common": (result.common or "").strip() or "확인 필요",
            "differences": (result.differences or "").strip() or "확인 필요",
        }
    return response


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML


HTML = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>논문 그림 읽기</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f3ed;color:#222b27;font:16px system-ui,sans-serif}
header{padding:24px clamp(16px,4vw,56px);background:#173b34;color:#fff}h1{margin:0;font-size:1.7rem}
main{max-width:1280px;margin:auto;padding:24px;display:grid;grid-template-columns:1.6fr 1fr;gap:24px}
section,aside{background:white;padding:18px;border:1px solid #dce1da;border-radius:12px;min-width:0}
nav{margin:14px 0;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
button{border:1px solid #9bb0a6;background:#fff;color:#173b34;border-radius:7px;padding:8px 12px;cursor:pointer}
button:disabled{opacity:.45;cursor:default}button[aria-pressed=true],#run{background:#173b34;color:white}
#stage{position:relative;touch-action:none;user-select:none;cursor:crosshair}img{display:block;width:100%;height:auto;pointer-events:none}
.overlay{position:absolute;pointer-events:none}.region{border:2px dashed #16765c;background:#35b99122}
.focus{border:2px solid #a65a06;background:#ffbd4650}.card{margin:12px 0;padding:12px;border:1px solid #dce1da;border-radius:8px}
blockquote{margin:6px 0;padding:8px 10px;border-left:3px solid #a9c5b9;background:#f4f7f4;overflow-wrap:anywhere}
h2{margin-top:0}p{line-height:1.5}@media(max-width:780px){main{grid-template-columns:1fr;padding:12px}}
</style>
<header><h1>논문 그림 읽기</h1></header>
<main><section aria-label="논문 원본">
<label for="file">논문 PDF</label> <input id="file" type="file" accept=".pdf,application/pdf">
<nav><button id="prev" disabled>이전</button><span id="page">–</span><button id="next" disabled>다음</button>
<label for="mode">분석 방식</label>
<select id="mode"><option value="standard">기존 방식</option><option value="comparison">비교 그림 (가로 배열)</option></select>
<label id="panel-count-label" hidden>패널 수
<select id="panel-count"><option value="2">2개</option><option value="3">3개</option></select></label>
<button id="run" disabled>선택 영역 분석</button></nav>
<div id="stage" hidden><img id="paper" alt="논문 PDF 페이지"></div>
</section><aside><h2>단계별 해설</h2><p id="status" role="status">PDF를 열고 그림이나 표의 범위를 드래그하세요.</p><div id="cards"></div></aside></main>
<script>
const el = id => document.getElementById(id);
const stage = el('stage'), paper = el('paper'), cards = el('cards'), status = el('status');
let page = 1, pages = 0, area = null, start = null, file = null, busy = false, imageUrl = null;
function controls(){
  el('file').disabled = busy;
  el('prev').disabled = busy || page <= 1;
  el('next').disabled = busy || page >= pages;
  el('run').disabled = busy || !area;
  el('mode').disabled = busy;
  el('panel-count').disabled = busy;
  el('panel-count-label').hidden = el('mode').value !== 'comparison';
  el('page').textContent = pages ? page + ' / ' + pages : '–';
}
async function request(path, target){
  const body = new FormData();
  body.append('file',file); body.append('page',target);
  if(path === '/analyze'){
    body.append('area',JSON.stringify(area));
    body.append('mode',el('mode').value);
    if(el('mode').value === 'comparison') body.append('panel_count',el('panel-count').value);
  }
  const response = await fetch(path,{method:'POST',body});
  if(!response.ok) throw new Error((await response.json()).detail || '요청에 실패했어요.');
  return response;
}
function overlay(bounds, kind){
  const box = document.createElement('div');
  box.className = 'overlay ' + kind;
  const [x,y,right,bottom] = bounds;
  Object.assign(box.style,{left:x*100+'%',top:y*100+'%',width:(right-x)*100+'%',height:(bottom-y)*100+'%'});
  stage.append(box);
}
function draw(cells = [], panelBounds){
  stage.querySelectorAll('.overlay').forEach(box => box.remove());
  if(!area) return;
  overlay(area,'region');
  if(panelBounds){
    overlay(panelBounds,'focus');
    return;
  }
  const [x,y,right,bottom] = area, w=(right-x)/3, h=(bottom-y)/3;
  for(const cell of cells){
    const col=(cell-1)%3, row=Math.floor((cell-1)/3);
    overlay([x+col*w,y+row*h,x+(col+1)*w,y+(row+1)*h],'focus');
  }
}
async function load(target){
  busy = true; area = null; start = null; cards.replaceChildren(); draw(); controls();
  stage.hidden = true;
  status.textContent = 'PDF를 여는 중이에요.';
  try{
    const response=await request('/page', target);
    const url=URL.createObjectURL(await response.blob());
    if(imageUrl) URL.revokeObjectURL(imageUrl);
    paper.src = imageUrl = url;
    await paper.decode();
    page=target; pages=Number(response.headers.get('X-Pages'));
    stage.hidden=false;
    status.textContent='그림이나 표의 범위를 드래그하세요.';
  }catch(error){pages=0; page=1; status.textContent=error.message;}
  finally{busy=false; controls();}
}
el('file').onchange = () => { file=el('file').files[0]; if(file) load(1); };
el('mode').onchange = controls;
el('prev').onclick = () => load(page-1);
el('next').onclick = () => load(page+1);
function point(event){
  const r=stage.getBoundingClientRect();
  const clamp = n => Math.max(0, Math.min(1,n));
  return [clamp((event.clientX-r.left)/r.width),clamp((event.clientY-r.top)/r.height)];
}
stage.onpointerdown = event => {
  if(busy || start || event.button!==0) return;
  stage.setPointerCapture(event.pointerId);
  start={point:point(event), id:event.pointerId}; area=null; cards.replaceChildren(); draw(); controls();
  status.textContent='그림이나 표의 범위를 드래그하세요.';
};
stage.onpointermove = event => {
  if(start?.id!==event.pointerId) return;
  const [x,y]=point(event), [sx,sy]=start.point;
  area=[Math.min(sx,x),Math.min(sy,y),Math.max(sx,x),Math.max(sy,y)];
  draw();
};
stage.onpointerup = event => {
  if(start?.id!==event.pointerId) return;
  stage.onpointermove(event);
  start=null;
  if(area[2]-area[0]<.01 || area[3]-area[1]<.01) area=null;
  draw(); controls();
};
stage.onpointercancel = event => {
  if(start?.id!==event.pointerId) return;
  start=null; area=null; draw(); controls();
};
el('run').onclick = async () => {
  busy=true; controls(); cards.replaceChildren(); draw();
  status.textContent='로컬 AI가 선택 영역을 읽고 있어요.';
  try{
    const response=await request('/analyze',page);
    const {steps,comparison}=await response.json();
    status.textContent=comparison ? '패널 이름을 누르면 원본에서 위치를 확인할 수 있어요.'
      : '단계를 누르면 AI가 짚은 위치를 원본에서 확인할 수 있어요.';
    steps.forEach((step,index) => {
      const card=document.createElement('article'); card.className='card';
      const button=document.createElement('button'); button.textContent=comparison ? step.title : (index+1)+'. '+step.title;
      button.setAttribute('aria-pressed','false');
      button.onclick=()=>{
        cards.querySelectorAll('button').forEach(item=>item.setAttribute('aria-pressed',String(item===button)));
        draw(step.cells,step.panel_bounds);
      };
      card.append(button);
      const description=document.createElement('p'); description.textContent=step.explanation; card.append(description);
      if(step.uncertainty){
        const note=document.createElement('p'); note.textContent='확인 필요 · '+step.uncertainty; card.append(note);
      }
      if(step.sources.length){
        const details=document.createElement('details'), summary=document.createElement('summary');
        summary.textContent='원문 근거 · '+page+'쪽'; details.append(summary);
        for(const source of step.sources){
          const quote=document.createElement('blockquote'); quote.textContent=source; details.append(quote);
        }
        card.append(details);
      }
      cards.append(card);
      if(index===0) button.click();
    });
    if(comparison){
      for(const [title,text] of [['공통점',comparison.common],['핵심 차이',comparison.differences]]){
        const heading=document.createElement('h3'); heading.textContent=title;
        const description=document.createElement('p'); description.textContent=text;
        cards.append(heading,description);
      }
    }
  }catch(error){status.textContent=error.message;}
  finally{busy=false; controls();}
};
</script></html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
