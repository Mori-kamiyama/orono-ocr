"""Document Structure IR v0.1 validation and Markdown rendering.

Preserves immutable OCR lines with 4-point quads
and vertical/horizontal orientation in `lines[]`, while representing logical structure via
line-ID references in `blocks[]` and document-level `relations[]`.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any
import unicodedata


SCHEMA_VERSION = '0.1'

STAGE1_MAIN_TYPES = ('heading', 'text', 'list_item', 'caption', 'footnote')
FURNITURE_TYPES = ('page_header', 'page_footer')
RESERVED_TYPES = ('table', 'formula', 'picture', 'code')
ALL_BLOCK_TYPES = STAGE1_MAIN_TYPES + FURNITURE_TYPES + RESERVED_TYPES
MAIN_STREAM_TYPES = STAGE1_MAIN_TYPES + RESERVED_TYPES

LIST_STYLES = ('ordered', 'unordered')
RELATION_TYPES = ('continues', 'caption_of', 'note_of', 'source_of', 'continues_table')
ACYCLIC_RELATION_TYPES = frozenset({'continues', 'continues_table'})
EDGE_LABELS = ('JOIN', 'NEW_PARA', 'SAME_HEADING', 'SECTION_BREAK')
# Parallel reading units on one page (newspapers, municipal bulletins): optional `groups[]`
# {id, type, block_ids}; each main block may carry `group`. Absent groups = one implicit article.
GROUP_TYPES = ('article', 'advertisement', 'sidebar')
GROUP_LABEL_JA = {'article': '記事', 'advertisement': '広告', 'sidebar': '囲み'}

_ASCII_WORD_CHAR = re.compile(r'[A-Za-z0-9]')
_ORDERED_LIST_PREFIX = re.compile(
    r'^(?:[(（\[［]\s*[0-9０-９]{1,3}\s*[)）\]］]'
    r'|[0-9０-９]{1,3}(?:[)）、:：]|[.．](?![0-9０-９]))'
    r'|[A-Za-z][.)）]\s+|[①-⑳]'
    r'|[0-9０-９]{1,3}\s+(?=[^\s0-9０-９])'
    # OCR can drop the space after an agenda number, as in １開会.
    r'|[1-9１-９](?=(?![年月日時分秒個人件円回行])[一-龯ぁ-ゖァ-ヺ]))\s*'
)
_UNORDERED_LIST_PREFIX = re.compile(r'^(?:[-*+]\s+|[・•●○■□◆◇▪▫▸▹※])\s*')


def _list_item_text(text: str, style: str) -> str:
    prefix = _ORDERED_LIST_PREFIX if style == 'ordered' else _UNORDERED_LIST_PREFIX
    return prefix.sub('', text, count=1)


@dataclass
class _ListItem:
    block: dict[str, Any]
    marker: str
    text: str
    children: list[_ListGroup] = field(default_factory=list)


@dataclass
class _ListGroup:
    style: str
    family: str
    anchor: tuple[int, str, float, float]
    items: list[_ListItem] = field(default_factory=list)


def _list_layout(blocks: list[dict[str, Any]], line_map: dict[str, dict[str, Any]]) -> list[Any]:
    """Infer list groups from marker families and the start of each source line."""
    result = []
    stack: list[_ListGroup] = []

    for block in blocks:
        line = line_map.get(next(iter(block['line_ids']), None))
        anchor = None
        if line is not None:
            x0, y0, x1, y1 = quad_to_bbox(line['quad'])
            vertical = line['orientation'] == 'vertical'
            anchor = (line['page'], line['orientation'], y0 if vertical else x0,
                      x1 - x0 if vertical else y1 - y0)

        def indentation(group: _ListGroup) -> int:
            if anchor is None or anchor[:2] != group.anchor[:2]:
                return 0
            delta = anchor[2] - group.anchor[2]
            return 0 if abs(delta) <= max(4, group.anchor[3] * 0.6) else (1 if delta > 0 else -1)

        if block['type'] != 'list_item':
            stack.clear()
            result.append(block)
            continue

        style = block.get('list_style') or 'unordered'
        text = block['text']
        prefix = _ORDERED_LIST_PREFIX if style == 'ordered' else _UNORDERED_LIST_PREFIX
        match = prefix.match(text)
        marker = match[0].strip() if match else ''
        family = 'label' if style == 'ordered' and marker and _decimal_marker(marker) is None else style
        depth = block.get('list_depth')
        if depth is not None:
            # Each extra level needs a preceding item to serve as its parent.
            has_group = depth < len(stack)
            del stack[depth + 1:]
            if has_group and (stack[-1].style, stack[-1].family) != (style, family):
                stack.pop()
                has_group = False
        else:
            has_group = False
            while stack:
                group = stack[-1]
                offset = indentation(group)
                if offset > 0 or (offset == 0 and family == 'label' and group.family == 'ordered'):
                    break
                if offset == 0 and style == group.style and (family == group.family or not marker):
                    has_group = True
                    break
                stack.pop()
            if (stack and style == stack[-1].style == 'unordered'
                    and not marker and indentation(stack[-1]) > 0):
                # Older annotations can label a separate continuation as a bullet.
                stack.clear()
                result.append({**block, 'type': 'text'})
                continue
        if not has_group:
            group = _ListGroup(style, family, anchor or (-1, '', 0, 0))
            container = stack[-1].items[-1].children if stack else result
            container.append(group)
            stack.append(group)
        stack[-1].items.append(_ListItem(block, marker, _list_item_text(text, style)))
    return result


def _decimal_marker(marker: str) -> int | None:
    normalized = unicodedata.normalize('NFKC', marker)
    match = re.fullmatch(r'([0-9]+)[.)、:]*', normalized)
    return int(match[1]) if match and marker[:1] not in '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳' else None


def bbox_to_quad(bbox: list[float]) -> list[list[float]]:
    x0, y0, x1, y1 = [float(v) for v in bbox]
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def quad_to_bbox(quad: list[list[float]]) -> list[float]:
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    return [min(xs), min(ys), max(xs), max(ys)]


def union_bbox(quads: list[list[list[float]]]) -> list[float]:
    if not quads:
        return [0.0, 0.0, 0.0, 0.0]
    bboxes = [quad_to_bbox(q) for q in quads]
    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    ]


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_valid_quad(quad: Any) -> bool:
    if not isinstance(quad, list) or len(quad) != 4:
        return False
    return all(
        isinstance(pt, list) and len(pt) == 2 and _is_finite_num(pt[0]) and _is_finite_num(pt[1])
        for pt in quad
    )


def validate_doc_ir(doc: dict[str, Any], *, allow_unleveled_headings: bool = False) -> list[str]:
    """Return a list of schema violation messages (empty list means valid)."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ['document root must be an object']

    if doc.get('schema_version') != SCHEMA_VERSION:
        errors.append(f"schema_version must be '{SCHEMA_VERSION}', got {doc.get('schema_version')!r}")
    if not isinstance(doc.get('doc_id'), str) or not doc['doc_id'].strip():
        errors.append('doc_id must be a non-empty string')

    pages = doc.get('pages')
    page_map: dict[int, dict[str, Any]] = {}
    if not isinstance(pages, list) or not pages:
        errors.append('pages must be a non-empty list')
    else:
        for idx, p in enumerate(pages):
            if not isinstance(p, dict):
                errors.append(f'pages[{idx}] must be an object')
                continue
            pno = p.get('page')
            if not isinstance(pno, int) or isinstance(pno, bool) or pno < 0:
                errors.append(f'pages[{idx}].page must be a non-negative int')
                continue
            if pno in page_map:
                errors.append(f'duplicate page index {pno}')
                continue
            w, h = p.get('width'), p.get('height')
            if not (_is_finite_num(w) and float(w) > 0 and _is_finite_num(h) and float(h) > 0):
                errors.append(f'pages[{idx}] must have positive finite width and height')
            page_map[pno] = p

    lines = doc.get('lines')
    line_map: dict[str, dict[str, Any]] = {}
    ignored_line_ids: set[str] = set()
    if not isinstance(lines, list):
        errors.append('lines must be a list')
    else:
        for idx, line in enumerate(lines):
            if not isinstance(line, dict):
                errors.append(f'lines[{idx}] must be an object')
                continue
            lid = line.get('id')
            if not isinstance(lid, str) or not lid:
                errors.append(f'lines[{idx}].id must be a non-empty string')
                continue
            if lid in line_map:
                errors.append(f'duplicate line id {lid!r}')
                continue
            pno = line.get('page')
            if type(pno) is not int or pno not in page_map:
                errors.append(f'line {lid!r} references unknown page {pno!r}')
            if not _is_valid_quad(line.get('quad')):
                errors.append(f'line {lid!r} has invalid 4-point quad')
            if line.get('orientation') not in ('horizontal', 'vertical'):
                errors.append(f"line {lid!r}.orientation must be 'horizontal' or 'vertical'")
            if not isinstance(line.get('text'), str):
                errors.append(f'line {lid!r}.text must be a string')
            order = line.get('order')
            if order is not None and (not isinstance(order, int) or isinstance(order, bool) or order < 0):
                errors.append(f'line {lid!r}.order must be a non-negative int or null')
            ign = line.get('ignore', False)
            if not isinstance(ign, bool):
                errors.append(f'line {lid!r}.ignore must be a boolean')
            elif ign:
                ignored_line_ids.add(lid)
            line_map[lid] = line

    blocks = doc.get('blocks')
    block_map: dict[str, dict[str, Any]] = {}
    assigned_lines: dict[str, str] = {}
    seen_reading_orders: set[int] = set()
    if not isinstance(blocks, list):
        errors.append('blocks must be a list')
    else:
        for idx, blk in enumerate(blocks):
            if not isinstance(blk, dict):
                errors.append(f'blocks[{idx}] must be an object')
                continue
            bid = blk.get('id')
            if not isinstance(bid, str) or not bid:
                errors.append(f'blocks[{idx}].id must be a non-empty string')
                continue
            if bid in block_map:
                errors.append(f'duplicate block id {bid!r}')
                continue
            btype = blk.get('type')
            if btype not in ALL_BLOCK_TYPES:
                errors.append(f'block {bid!r} has unknown type {btype!r}')
            if btype == 'heading':
                lvl = blk.get('level')
                if lvl is None:
                    if not allow_unleveled_headings:
                        errors.append(f'heading block {bid!r} missing integer level >= 1')
                elif not isinstance(lvl, int) or isinstance(lvl, bool) or lvl < 1:
                    errors.append(f'heading block {bid!r} level must be int >= 1, got {lvl!r}')
            if btype == 'list_item' and 'list_style' in blk and blk['list_style'] is not None:
                if blk['list_style'] not in LIST_STYLES:
                    errors.append(f'list_item block {bid!r} invalid list_style {blk["list_style"]!r}')

            if 'list_depth' in blk:
                depth = blk['list_depth']
                if btype != 'list_item' or type(depth) is not int or depth < 0:
                    errors.append(f'block {bid!r} list_depth requires a list item and non-negative integer')

            ro = blk.get('reading_order')
            if btype in FURNITURE_TYPES:
                if ro is not None:
                    errors.append(f'furniture block {bid!r} ({btype}) must have reading_order=null')
            else:
                if not isinstance(ro, int) or isinstance(ro, bool) or ro < 0:
                    errors.append(f'main block {bid!r} ({btype}) must have non-negative int reading_order')
                elif ro in seen_reading_orders:
                    errors.append(f'duplicate reading_order {ro} on block {bid!r}')
                else:
                    seen_reading_orders.add(ro)

            lids = blk.get('line_ids')
            if not isinstance(lids, list):
                errors.append(f'block {bid!r}.line_ids must be a list')
            else:
                if not lids and btype not in ('picture', 'table', 'formula'):
                    errors.append(f'block {bid!r} ({btype}) must contain at least one line_id')
                for lid in lids:
                    if not isinstance(lid, str) or lid not in line_map:
                        errors.append(f'block {bid!r} references unknown line_id {lid!r}')
                    elif lid in ignored_line_ids:
                        errors.append(f'block {bid!r} includes ignored line_id {lid!r}')
                    elif lid in assigned_lines:
                        errors.append(f'line_id {lid!r} assigned to multiple blocks ({assigned_lines[lid]!r}, {bid!r})')
                    else:
                        assigned_lines[lid] = bid
            block_map[bid] = blk

    for lid in line_map:
        if lid not in ignored_line_ids and lid not in assigned_lines:
            errors.append(f'non-ignored line_id {lid!r} is not assigned to any block')

    groups = doc.get('groups')
    if groups is not None:
        if not isinstance(groups, list):
            errors.append('groups must be a list')
        else:
            gids = set()
            for idx, g in enumerate(groups):
                if not isinstance(g, dict) or not isinstance(g.get('id'), str) or not g['id']:
                    errors.append(f'groups[{idx}] needs a non-empty string id')
                    continue
                if g['id'] in gids:
                    errors.append(f'duplicate group id {g["id"]!r}')
                gids.add(g['id'])
                if g.get('type') not in GROUP_TYPES:
                    errors.append(f'group {g["id"]!r} has unknown type {g.get("type")!r}')
                for bid in g.get('block_ids') or []:
                    if bid not in block_map:
                        errors.append(f'group {g["id"]!r} references unknown block {bid!r}')
                    elif block_map[bid].get('group') != g['id']:
                        errors.append(f'block {bid!r} listed in group {g["id"]!r} but carries group {block_map[bid].get("group")!r}')
            for bid, blk in block_map.items():
                if blk.get('group') is not None and blk['group'] not in gids:
                    errors.append(f'block {bid!r} references unknown group {blk["group"]!r}')

    relations = doc.get('relations', [])
    if not isinstance(relations, list):
        errors.append('relations must be a list')
    else:
        seen_rels: set[tuple[str, str, str]] = set()
        acyclic_edges: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for idx, rel in enumerate(relations):
            if not isinstance(rel, dict):
                errors.append(f'relations[{idx}] must be an object')
                continue
            rtype, src, dst = rel.get('type'), rel.get('src'), rel.get('dst')
            if rtype not in RELATION_TYPES:
                errors.append(f'relations[{idx}] has unknown type {rtype!r}')
                continue
            if not all(isinstance(bid, str) and bid in block_map for bid in (src, dst)):
                errors.append(f'relations[{idx}] references unknown block ({src!r} -> {dst!r})')
                continue
            if src == dst:
                errors.append(f'relations[{idx}] has self-loop on {src!r}')
                continue
            key = (rtype, src, dst)
            if key in seen_rels:
                errors.append(f'duplicate relation {key}')
                continue
            seen_rels.add(key)
            if rtype == 'continues':
                a, b = block_map[src], block_map[dst]
                if a['type'] != 'text' or b['type'] != 'text':
                    errors.append(f'continues must join text blocks ({src!r} -> {dst!r})')
                elif type(a.get('reading_order')) is not int or type(b.get('reading_order')) is not int or a['reading_order'] >= b['reading_order']:
                    errors.append(f'continues must follow reading order ({src!r} -> {dst!r})')
            if rtype in ACYCLIC_RELATION_TYPES:
                acyclic_edges[rtype][src].append(dst)

        for rtype, adj in acyclic_edges.items():
            # Cycle and fan-out/fan-in checks for continuation chains.
            in_deg: dict[str, int] = defaultdict(int)
            for s, ds in adj.items():
                if len(ds) > 1:
                    errors.append(f'{rtype} relation has multiple outgoing edges from {s!r}')
                for d in ds:
                    in_deg[d] += 1
                    if in_deg[d] > 1:
                        errors.append(f'{rtype} relation has multiple incoming edges to {d!r}')
            visited: set[str] = set()
            for start in adj:
                if start in visited:
                    continue
                path: set[str] = set()
                cur: str | None = start
                while cur is not None:
                    if cur in path:
                        errors.append(f'cycle detected in {rtype} relations involving {cur!r}')
                        break
                    if cur in visited:
                        break
                    path.add(cur)
                    visited.add(cur)
                    nxts = adj.get(cur, [])
                    cur = nxts[0] if nxts else None

    return errors


def assert_valid_doc_ir(doc: dict[str, Any], *, allow_unleveled_headings: bool = False) -> None:
    errs = validate_doc_ir(doc, allow_unleveled_headings=allow_unleveled_headings)
    if errs:
        raise ValueError('Invalid Document IR:\n- ' + '\n- '.join(errs))


def join_line_texts(texts: list[str], *, join_cjk_no_space: bool = True) -> str:
    """Concatenate OCR line texts cleanly (insert space between ASCII word boundaries, join CJK tightly)."""
    out = ''
    for raw in texts:
        part = (raw or '').strip()
        if not part:
            continue
        if not out:
            out = part
            continue
        if out.endswith('-') and len(out) >= 2 and _ASCII_WORD_CHAR.match(out[-2]) and _ASCII_WORD_CHAR.match(part[0]):
            out = out + part
        elif not join_cjk_no_space or (out[-1].isascii() and part[0].isascii() and _ASCII_WORD_CHAR.match(part[0])):
            out = out + ' ' + part
        else:
            out = out + part
    return out


def block_text(block: dict[str, Any], line_map: dict[str, dict[str, Any]]) -> str:
    if block.get('content') is not None:
        return str(block['content'])
    return join_line_texts([line_map[lid]['text'] for lid in block.get('line_ids', []) if lid in line_map])


def _merge_continues_blocks(doc: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return main-stream blocks in reading order with `continues` chains merged for export."""
    line_map = {l['id']: l for l in doc['lines']}
    blocks = doc['blocks']
    main_blocks = sorted(
        [b for b in blocks if b['type'] not in FURNITURE_TYPES and b.get('reading_order') is not None],
        key=lambda b: b['reading_order'],
    )
    by_id = {b['id']: b for b in main_blocks}
    cont_next: dict[str, str] = {}
    cont_prev: dict[str, str] = {}
    for rel in doc.get('relations', []):
        if rel.get('type') == 'continues' and rel['src'] in by_id and rel['dst'] in by_id:
            cont_next[rel['src']] = rel['dst']
            cont_prev[rel['dst']] = rel['src']

    merged: list[dict[str, Any]] = []
    consumed: set[str] = set()
    for blk in main_blocks:
        bid = blk['id']
        if bid in consumed or bid in cont_prev:
            continue
        chain_ids = [bid]
        cur = bid
        while cur in cont_next and cont_next[cur] not in consumed:
            cur = cont_next[cur]
            chain_ids.append(cur)
        for cid in chain_ids:
            consumed.add(cid)
        all_line_ids = [lid for cid in chain_ids for lid in by_id[cid].get('line_ids', [])]
        merged.append({
            **blk,
            'merged_block_ids': chain_ids,
            'line_ids': all_line_ids,
            'text': join_line_texts([line_map[lid]['text'] for lid in all_line_ids if lid in line_map]),
        })
    return merged, line_map


def to_markdown(doc: dict[str, Any], *, include_furniture: bool = False) -> str:
    """Export Document IR to clean Markdown (lossy human-readable view)."""
    merged, line_map = _merge_continues_blocks(doc)
    parts: list[str] = []
    footnote_idx = 0

    if include_furniture:
        for blk in doc['blocks']:
            if blk['type'] in FURNITURE_TYPES:
                txt = block_text(blk, line_map)
                parts.append(f'<!-- {blk["type"]}: {txt} -->')

    def render_list(group: _ListGroup, indent: str = '') -> str:
        lines = []
        next_number = 1
        for item in group.items:
            if group.style == 'ordered' and group.family != 'label':
                number = _decimal_marker(item.marker)
                number = next_number if number is None else number
                marker = f'{number}. '
                next_number = number + 1
                text = item.text
            else:
                marker = '- '
                text = f'{item.marker} {item.text}' if group.family == 'label' and item.marker else item.text
            lines.append(indent + marker + text)
            child_indent = indent + ' ' * len(marker)
            for child in item.children:
                if child.style == 'ordered' and child.family != 'label' and _decimal_marker(child.items[0].marker) not in (None, 1):
                    # A numbered list starting above 1 cannot interrupt a Markdown paragraph.
                    lines.append('')
                lines.append(render_list(child, child_indent))
        return '\n'.join(lines).rstrip()

    group_type = {g['id']: g.get('type', 'article') for g in doc.get('groups') or []}
    current_group = None

    def first_block(item):
        return item.items[0].block if isinstance(item, _ListGroup) else item

    for blk in _list_layout(merged, line_map):
        gid = first_block(blk).get('group')
        if group_type and gid is not None and gid != current_group:
            if current_group is not None:
                parts.append('---')
            if group_type.get(gid, 'article') != 'article':
                parts.append(f'<!-- {group_type[gid]} -->')
            current_group = gid
        if isinstance(blk, _ListGroup):
            parts.append(render_list(blk))
            continue
        btype = blk['type']
        txt = blk['text'] if 'text' in blk else block_text(blk, line_map)

        if btype == 'heading':
            lvl = max(1, min(6, int(blk.get('level') or 1)))
            parts.append(f'{"#" * lvl} {txt}')
        elif btype == 'text':
            parts.append(txt)
        elif btype == 'caption':
            parts.append(f'*{txt}*')
        elif btype == 'footnote':
            footnote_idx += 1
            parts.append(f'[^{footnote_idx}]: {txt}')
        elif btype == 'formula':
            parts.append(f'$$\n{txt}\n$$')
        elif btype == 'code':
            parts.append(f'```\n{txt}\n```')
        elif btype == 'table':
            parts.append(blk.get('html') or txt)
        elif btype == 'picture':
            parts.append(f'![{txt or blk["id"]}]({blk.get("src", "")})')

    return '\n\n'.join(parts) + ('\n' if parts else '')


