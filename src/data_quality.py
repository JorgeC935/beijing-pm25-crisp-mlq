from psycopg.types.json import Jsonb
from .data_import import classify_row, validate_row, read_rows, UCI_COLUMNS
from .schemas import MEASUREMENTS


def existing_rows(conn):
    return {row['observed_at']: {key: row[key] for key in MEASUREMENTS} for row in conn.execute('SELECT * FROM observations').fetchall()}


def insert_rows(conn, rows, upload_id):
    columns = ','.join(['observed_at', *MEASUREMENTS, 'source', 'is_simulated', 'upload_id'])
    with conn.cursor().copy(f'COPY observations ({columns}) FROM STDIN') as copy:
        for at, values in rows:
            copy.write_row((at, *(values[k] for k in MEASUREMENTS), 'csv', False, upload_id))


def upload_csv(conn, raw, filename):
    rows = read_rows(raw)
    existing = existing_rows(conn)
    counts = dict(received=len(rows), valid=0, missing=0, invalid=0, duplicate=0, conflict=0)
    upload_id = conn.execute('INSERT INTO data_uploads(filename,kind,row_count) VALUES (%s,%s,0) RETURNING id', (filename,'historical')).fetchone()['id']
    accepted, issues = [], []
    for number, raw_row in enumerate(rows, 2):
        kind, at, values, errors, missing, previous = classify_row(raw_row, existing)
        counts[kind] += 1
        if kind == 'valid':
            accepted.append((at, values))
            existing[at] = values
        else:
            if kind == 'missing':
                existing[at] = values
            issues.append((upload_id, number, kind, Jsonb(raw_row), Jsonb(errors), Jsonb(missing), Jsonb(previous) if previous is not None else None, 'discarded' if kind=='duplicate' else 'pending'))
    insert_rows(conn, accepted, upload_id)
    with conn.cursor().copy('COPY import_issues(upload_id,row_number,kind,raw,errors,missing,existing,status) FROM STDIN') as copy:
        for row in issues:
            copy.write_row(row)
    conn.execute('UPDATE data_uploads SET summary=%s WHERE id=%s', (Jsonb(counts), upload_id))
    return upload_summary(conn, upload_id)


def upload_summary(conn, upload_id):
    upload = conn.execute('SELECT * FROM data_uploads WHERE id=%s', (upload_id,)).fetchone()
    if not upload:
        raise ValueError('Carga inexistente.')
    counts = conn.execute("SELECT count(*) FILTER (WHERE status='pending') AS pending, count(*) FILTER (WHERE status='inserted') AS resolved_inserted, count(*) FILTER (WHERE status='updated') AS updated, count(*) FILTER (WHERE status='discarded') AS discarded FROM import_issues WHERE upload_id=%s", (upload_id,)).fetchone()
    current = conn.execute('SELECT count(*) AS n,min(observed_at) AS first,max(observed_at) AS last FROM observations WHERE upload_id=%s', (upload_id,)).fetchone()
    conn.execute('UPDATE data_uploads SET row_count=%s,first_time=%s,last_time=%s WHERE id=%s', (current['n'],current['first'],current['last'],upload_id))
    return dict(id=upload_id, filename=upload['filename'], **upload['summary'], **counts, inserted=upload['summary'].get('valid',0)+counts['resolved_inserted'])


def resolve_issue(conn, issue, action, corrections=None):
    if issue['status'] != 'pending':
        return 'already_resolved'
    raw = dict(issue['raw'])
    if corrections:
        raw.update({k:str(v) if v is not None else '' for k,v in corrections.items() if k in raw})
    at, values, errors, missing = validate_row(raw)
    automatic = action == 'auto'
    if automatic:
        if errors and set(errors).issubset(set(UCI_COLUMNS)):
            for key in errors:
                raw[key] = ''
            at, values, errors, missing = validate_row(raw)
        if errors:
            action = 'discard'
        else:
            action = 'accept'
    if action == 'discard':
        status = 'discarded'
    else:
        if errors:
            raise ValueError('Corrige primero: '+', '.join(errors))
        previous = conn.execute('SELECT * FROM observations WHERE observed_at=%s', (at,)).fetchone()
        if previous:
            compatible = all(previous[k] is None or v is None or previous[k] == v for k,v in values.items())
            additions = {k:v for k,v in values.items() if previous[k] is None and v is not None}
            if automatic and compatible and additions and not previous['is_simulated']:
                assignments = ','.join(f'{k}=%s' for k in additions)
                conn.execute(f'UPDATE observations SET {assignments} WHERE observed_at=%s', (*additions.values(),at))
                if 'pm25' in additions:
                    conn.execute('UPDATE prediction_results SET validated_at=NULL WHERE target_at=%s', (at,))
                status = 'updated'
            elif all(previous[k]==v for k,v in values.items()) or action == 'accept':
                status = 'discarded'
            elif action == 'replace':
                assignments = ','.join(f'{k}=%s' for k in MEASUREMENTS)
                conn.execute(f"UPDATE observations SET {assignments},source='csv',is_simulated=FALSE,upload_id=%s WHERE observed_at=%s", (*(values[k] for k in MEASUREMENTS),issue['upload_id'],at))
                conn.execute('UPDATE prediction_results SET validated_at=NULL WHERE target_at=%s', (at,))
                status = 'updated'
            else:
                raise ValueError('Acción desconocida.')
        else:
            insert_rows(conn, [(at,values)], issue['upload_id'])
            status = 'inserted'
    conn.execute('UPDATE import_issues SET status=%s,resolution=%s WHERE id=%s', (status,Jsonb(dict(action='auto' if automatic else action, corrected=raw)),issue['id']))
    return status
