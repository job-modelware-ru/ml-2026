"""Report fixture coverage for the dated availability collection pilot."""
import argparse
import csv
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
import re
from urllib.parse import urlparse


def timestamp(raw):
    value = datetime.fromisoformat(raw)
    if value.tzinfo is None:
        raise ValueError('Timestamp requires a timezone')
    return value


def audit(fixtures, observations):
    by_id = {row['fixture_id']: row for row in fixtures}
    if len(by_id) != len(fixtures):
        raise ValueError('Duplicate fixture ID')
    coverage = {key: set() for key in by_id}
    rejected = []
    for line, row in enumerate(observations, start=2):
        try:
            fixture = by_id[row['fixture_id']]
            cutoff = timestamp(fixture['kickoff']) - timedelta(days=1)
            seen = timestamp(row['seen_at'])
            source = urlparse(row['source_url'])
            if source.scheme != 'https' or not source.hostname:
                raise ValueError('HTTPS source required')
            if not re.fullmatch(r'[0-9a-fA-F]{64}', row['sha256']):
                raise ValueError('Missing snapshot hash')
            if seen > cutoff:
                raise ValueError('Observed after cutoff')
            if row['kind'] == 'news' and row['side'] in ('home', 'away'):
                if seen < cutoff - timedelta(days=3):
                    raise ValueError('News snapshot older than the pilot window')
                stream = row['side']
            elif row['kind'] == 'market' and not row['side']:
                quote = timestamp(row['quote_at'])
                if not cutoff - timedelta(minutes=30) <= quote <= seen:
                    raise ValueError('Quote outside the window or observed before publication')
                prices = [float(row[f'odds_{label}']) for label in ('A', 'D', 'H')]
                if not all(isfinite(p) and p > 1 for p in prices):
                    raise ValueError('Invalid decimal 1X2 prices')
                stream = 'market'
            else:
                raise ValueError('Invalid kind or side')
            coverage[row['fixture_id']].add(stream)
        except (ValueError, KeyError) as error:
            rejected.append({'line': line, 'fixture_id': row.get('fixture_id', ''), 'reason': str(error)})
    rows = []
    for key, fixture in by_id.items():
        cutoff = timestamp(fixture['kickoff']) - timedelta(days=1)
        missing = [name for name in ('home', 'away', 'market') if name not in coverage[key]]
        rows.append(dict(fixture, cutoff=cutoff.isoformat(), complete=not missing, missing='|'.join(missing)))
    return rows, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('observations', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with args.fixtures.open(encoding='utf-8-sig', newline='') as source:
        fixtures = list(csv.DictReader(source))
    with args.observations.open(encoding='utf-8-sig', newline='') as source:
        rows, rejected = audit(fixtures, list(csv.DictReader(source)))
    for name, records, fields in [
        ('coverage', rows, ['fixture_id','round','kickoff','home','away','cutoff','complete','missing']),
        ('rejected', rejected, ['line','fixture_id','reason']),
    ]:
        with (args.output/f'{name}.csv').open('w', encoding='utf-8', newline='') as target:
            writer = csv.DictWriter(target, fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    print(f"Coverage: {sum(row['complete'] for row in rows)}/{len(rows)}; rejected observations: {len(rejected)}")


if __name__ == '__main__':
    main()
