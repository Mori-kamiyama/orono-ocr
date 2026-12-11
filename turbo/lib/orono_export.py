"""Derived views of Orono v1. PDF accepts the same displayed PIL rasters as OCR."""

import re

import io

import json

import math

from xml.etree import ElementTree as ET

from orono_document_ir import assert_valid_doc_ir, quad_to_bbox, to_markdown

def _pages(doc):
    if doc.get('orono_version') != '1.0':
        raise ValueError('expected Orono document 1.0')
    assert_valid_doc_ir(doc)
    groups = {p['page']: [] for p in doc['pages']}
    for line in doc['lines']:
        groups[line['page']].append(line)
    for page in doc['pages']:
        lines = sorted(groups[page['page']], key=lambda line: line['order'])
        if [line['order'] for line in lines] != list(range(len(lines))):
            raise ValueError('expected contiguous page-local line order')
        yield page, lines

def _hocr(doc, pages):
    root = ET.Element('html', lang='ja')
    head = ET.SubElement(root, 'head')
    ET.SubElement(head, 'meta', charset='utf-8')
    ET.SubElement(head, 'title').text = doc['doc_id']
    ET.SubElement(head, 'meta', name='ocr-capabilities',
                  content='ocr_page ocr_line ocrp_bbox ocrp_poly')
    body = ET.SubElement(root, 'body')
    for page, lines in pages:
        node = ET.SubElement(body, 'div', {'class': 'ocr_page', 'id': f"page_{page['page']}",
                             'title': f"bbox 0 0 {page['width']} {page['height']}"})
        for line in lines:
            x, y, r, b = quad_to_bbox(line['quad'])
            poly = ' '.join(str(round(v)) for pt in line['quad'] for v in pt)
            attrs = {'class': 'ocr_line', 'id': f"line_{page['page']}_{line['order']}",
                     'data-line-id': line['id'], 'data-quad': json.dumps(line['quad']),
                     'title': f'bbox {math.floor(x)} {math.floor(y)} {math.ceil(r)} {math.ceil(b)}; poly {poly}',
                     'style': 'writing-mode: ' + ('vertical-rl' if line['orientation'] == 'vertical' else 'horizontal-tb')}
            ET.SubElement(node, 'span', attrs).text = line['text']
    return ET.tostring(root, encoding='unicode', method='html')

def _alto(pages):
    root = ET.Element('alto', xmlns='http://www.loc.gov/standards/alto/ns-v4#', SCHEMAVERSION='4.4')
    ET.SubElement(ET.SubElement(root, 'Description'), 'MeasurementUnit').text = 'pixel'
    layout = ET.SubElement(root, 'Layout')
    for page, lines in pages:
        dims = dict(WIDTH=str(page['width']), HEIGHT=str(page['height']))
        node = ET.SubElement(layout, 'Page', ID=f"P{page['page']}", PHYSICAL_IMG_NR=str(page['page'] + 1), **dims)
        area = ET.SubElement(node, 'PrintSpace', HPOS='0', VPOS='0', **dims)
        for i, line in enumerate(lines):
            x, y, r, b = quad_to_bbox(line['quad'])
            box = dict(HPOS=str(x), VPOS=str(y), WIDTH=str(r-x), HEIGHT=str(b-y))
            # UTF-8 hex gives a reversible XML ID even for spaces and punctuation.
            ident = 'L' + line['id'].encode().hex()
            block = ET.SubElement(area, 'TextBlock', ID='B'+ident, **box)
            if i+1 < len(lines):
                block.set('IDNEXT', 'BL'+lines[i+1]['id'].encode().hex())
            row = ET.SubElement(block, 'TextLine', ID=ident, **box,
                                BASEDIRECTION='ttb' if line['orientation'] == 'vertical' else 'ltr')
            ET.SubElement(ET.SubElement(row, 'Shape'), 'Polygon',
                          POINTS=' '.join(f'{a},{b}' for a,b in line['quad']))
            ET.SubElement(row, 'String', CONTENT=line['text'], **box)
    return ET.tostring(root, encoding='unicode')

def _pdf(pages, images):
    try:
        import pymupdf as pdf
    except ModuleNotFoundError as exc:
        if exc.name != "pymupdf":
            raise
        raise RuntimeError("PDF export requires PyMuPDF (install the orono-ocr[pdf] extra)") from exc
    if images is None or len(images) != len(pages):
        raise ValueError('PDF needs one displayed raster per page')
    font = pdf.Font('japan')
    with pdf.open() as result:
        for (info, lines), image in zip(pages, images):
            w, h = image.size
            if (w, h) != (info['width'], info['height']):
                raise ValueError('raster dimensions disagree with document')
            page = result.new_page(width=w, height=h)  # 1 PDF point per raster pixel
            buf = io.BytesIO()
            image.save(buf, format='PNG')
            page.insert_image(page.rect, stream=buf.getvalue())
            for line in lines:
                if not line['text']:
                    continue
                # Average the two ends of the quad to fit a straight text baseline.
                axis = 1 if line['orientation'] == 'vertical' else 0
                pts = sorted(line['quad'], key=lambda p: p[axis])
                start, end = [(pdf.Point(*a) + pdf.Point(*b)) / 2 for a, b in (pts[:2], pts[2:])]
                direction = end - start
                length = abs(direction)
                if length == 0:
                    raise ValueError(f"zero-length line {line['id']!r}")
                dx, dy = direction / length
                normal = pdf.Point(-dy, dx)
                edge = pdf.Point(*pts[1]) - pdf.Point(*pts[0])
                thickness = abs(edge.x * normal.x + edge.y * normal.y)
                size = thickness / (font.ascender - font.descender)
                # A missing CID extracts as NUL. Mark one invisible substitute
                # glyph per unsupported code point with its Unicode ActualText.
                chunks = []
                supported = []
                # Keep variation selectors with their base glyph: they have
                # no independent advance or bounding box in the source text.
                for match in re.finditer(r'.[\ufe00-\ufe0f\U000e0100-\U000e01ef]*', line['text'], re.DOTALL):
                    cluster = match.group()
                    glyph = cluster[0]
                    present = font.has_glyph(ord(glyph))
                    if present and len(cluster) == 1:
                        supported.append(glyph)
                    else:
                        if supported:
                            chunks.append((''.join(supported), None))
                            supported.clear()
                        chunks.append((glyph if present else '口', cluster))
                if supported:
                    chunks.append((''.join(supported), None))
                advance = sum(font.text_length(chunk, fontsize=size) for chunk, _ in chunks)
                if advance <= 0:
                    raise ValueError(f"zero-area text {line['id']!r}")
                origin = start + normal * (size * font.ascender - thickness / 2)
                scale = length / advance
                matrix = pdf.Matrix(dx * scale, -dy * scale, dy, dx, 0, 0)
                cursor = pdf.Point(origin)
                for chunk, replacement in chunks:
                    writer = pdf.TextWriter(page.rect)
                    writer.append(cursor, chunk, font=font, fontsize=size)
                    writer.write_text(page, render_mode=3, morph=(origin, matrix))
                    if replacement is not None:
                        ref = page.get_contents()[-1]
                        actual = replacement.encode('utf-16-be').hex().encode('ascii')
                        prefix = b'/Span <</ActualText <FEFF' + actual + b'>>> BDC\n'
                        result.update_stream(ref, prefix + result.xref_stream(ref) + b'\nEMC\n')
                    cursor.x += font.text_length(chunk, fontsize=size)
        result.subset_fonts()
        return result.tobytes(deflate=True, garbage=4)

def export_document(doc, fmt, *, images=None):
    """Return serialized OCR output or searchable PDF bytes."""
    pages = list(_pages(doc))
    if fmt == 'json':
        return json.dumps(doc, ensure_ascii=False, allow_nan=False)
    if fmt == 'hocr':
        return _hocr(doc, pages)
    if fmt == 'alto':
        return _alto(pages)
    if fmt == 'markdown':
        return to_markdown(doc)
    if fmt == 'text':
        return '\f'.join('\n'.join(line['text'] for line in lines) for _, lines in pages)
    if fmt == 'pdf':
        return _pdf(pages, images)
    raise ValueError(f'unknown export format {fmt!r}')
