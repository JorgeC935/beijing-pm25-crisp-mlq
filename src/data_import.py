import csv
import io
import math
from datetime import datetime

UCI_COLUMNS = dict(zip(
    ['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM','wd'],
    ['pm25','pm10','so2','no2','co','o3','temp','pres','dewp','rain','wspm','wd']))
WIND = set('N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW'.split())
FIELDS = ['year','month','day','hour','station',*UCI_COLUMNS]


def read_rows(raw):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    if not set(FIELDS).issubset(reader.fieldnames or []):
        raise ValueError('El CSV necesita las columnas originales de Wanliu.')
    rows = []
    for row in reader:
        clean = {key: row.get(key) for key in FIELDS}
        if None in row or any(value is None for value in clean.values()):
            clean['_structure_error'] = 'Cantidad de columnas incorrecta'
        rows.append(clean)
    if not rows:
        raise ValueError('El CSV está vacío.')
    if len(rows) > 50000:
        raise ValueError('Máximo 50.000 filas por carga.')
    return rows


def validate_row(raw):
    errors, missing, values = {}, [], {}
    if raw.get('_structure_error'):
        errors['_structure_error'] = raw['_structure_error']
    try:
        at = datetime(*(int(str(raw[k]).strip()) for k in ('year','month','day','hour')))
        if not 1900 <= at.year <= 2100:
            raise ValueError()
    except (ValueError, TypeError, KeyError):
        at = None
        errors['date'] = 'Fecha u hora inválida'
    if str(raw.get('station','')).strip().lower() != 'wanliu':
        errors['station'] = 'Solo se admite Wanliu'
    for field, name in UCI_COLUMNS.items():
        text = str(raw.get(field) or '').strip()
        if text.lower() in ('','na','nan','null','none'):
            values[name] = None
            missing.append(field)
            continue
        if name == 'wd':
            values[name] = text.upper()
            if values[name] not in WIND:
                errors[field] = 'Dirección inválida'
            continue
        try:
            value = float(text)
            if not math.isfinite(value) or (name not in ('temp','dewp') and value < 0) or (name == 'pres' and value <= 0):
                raise ValueError()
            values[name] = value
        except ValueError:
            values[name] = None
            errors[field] = 'Valor numérico inválido'
    return at, values, errors, missing


def classify_row(raw, existing):
    at, values, errors, missing = validate_row(raw)
    previous = existing.get(at)
    if errors:
        kind = 'invalid'
    elif previous is not None:
        kind = 'duplicate' if all(previous[k] == v for k,v in values.items()) else 'conflict'
    elif missing:
        kind = 'missing'
    else:
        kind = 'valid'
    return kind, at, values, errors, missing, previous
