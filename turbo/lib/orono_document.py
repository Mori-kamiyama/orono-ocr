"""Orono OCR document 1.0, a profile of Document Structure IR 0.1.

Page dimensions and quads refer to the displayed input raster (after rotation),
in pixels, origin top left, +x right, +y down. Preserve the backend's cyclic
vertex sequence. Input lines are in the reading-order stage's final sequence.
Recognition confidence is nullable; detector scores have a separate field.
"""

from __future__ import annotations

from math import isfinite

from orono_document_ir import SCHEMA_VERSION, assert_valid_doc_ir

def _score(value, field):
    if value is not None and (type(value) not in (int, float) or
                              not isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f'{field} must be null or a finite probability')
    return value

def build_document(doc_id, pages, models):
    """Adapt ordered OCR predictions to IR, using one neutral text block per line."""
    for stage in ('detector', 'recognizer', 'reading_order'):
        model = models.get(stage)
        if not isinstance(model, dict) or any(
            not isinstance(model.get(key), str) or not model[key].strip()
            for key in ('name', 'version')
        ):
            raise ValueError(f'{stage} needs a model name and version')

    document = dict(schema_version=SCHEMA_VERSION, orono_version='1.0', doc_id=doc_id,
                    models=models, pages=[], lines=[], blocks=[], relations=[])
    for number, page in enumerate(pages):
        if type(page['page']) is not int or page['page'] != number:
            raise ValueError('pages must be in contiguous zero-based order')
        document['pages'].append({key: page[key] for key in ('page', 'width', 'height')})
        for order, prediction in enumerate(page['lines']):
            line = {key: prediction[key] for key in ('id', 'quad', 'orientation', 'text')}
            line.update(page=number, order=order, confidence=_score(
                prediction.get('confidence'), 'confidence'))
            if 'detection_score' in prediction:
                line['detection_score'] = _score(prediction['detection_score'], 'detection_score')
            document['lines'].append(line)
            index = len(document['blocks'])
            document['blocks'].append(dict(id=f'b{index}', type='text',
                                           line_ids=[line['id']], reading_order=index))
    assert_valid_doc_ir(document)
    return document
