import argparse
import csv
import json
from pathlib import Path
from .experiment import ROOT, MODES

LABELS = {
    'sasrec': 'SASRec (1 negative, BCE)',
    'bce32': 'SASRec (32 negatives, BCE)',
    'baseline': 'gSASRec',
    'text': 'gSASRec + text',
    'text_rating': 'gSASRec + text + ratings',
    'fixed': 'gSASRec + fixed semantic mixture',
    'curriculum': 'gSASRec + curriculum sampling',
    'confidence': 'gSASRec + confidence-adaptive sampling',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/gsasrec_suite')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    results = []
    hashes = set()
    for mode in MODES:
        run = args.output / f'{mode}_seed{args.seed}'
        config = json.loads((run / 'config.json').read_text())
        hashes.add(config['backbone_sha256'])
        summary = json.loads((run / 'summary.json').read_text())
        validation = json.loads((run / 'validation.json').read_text())
        test_path = run / 'test_reload.json'
        test = json.loads(test_path.read_text()) if test_path.exists() else None
        results.append(dict(model=LABELS[mode], mode=mode, **{
            'best_epoch': summary['best_epoch'], 'validation': validation, 'test': test,
            'smoke_run': config['smoke_run'],
        }))
    if len(hashes) != 1:
        raise ValueError('Backbone initialization differs across runs')
    baseline = next(row for row in results if row['mode'] == 'baseline')
    alias = dict(baseline, model='gSASRec uniform control (same baseline run)', mode='uniform_alias')
    results.insert(5, alias)
    tables = []
    for group, title in [('all_users', 'All users'), ('without_boundary_ties', 'Without boundary ties')]:
        table = [f'## {title}', '', '| Model | Epoch | Val Recall@10 | Val NDCG@10 | Test Recall@10 | Test NDCG@10 |', '|---|---:|---:|---:|---:|---:|']
        csv_rows = []
        for row in results:
            val = row['validation'][group]
            test = row['test'][group] if row['test'] else {}
            values = [val['recall_at_10'], val['ndcg_at_10'], test.get('recall_at_10'), test.get('ndcg_at_10')]
            formatted = ['Pending' if value is None else f'{value:.6f}' for value in values]
            table.append('| ' + ' | '.join([row['model'], str(row['best_epoch'])] + formatted) + ' |')
            csv_rows.append([row['model'], row['best_epoch']] + values)
        tables.append('\n'.join(table))
        with (args.output / f'{group}.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['model', 'best_epoch', 'validation_recall_at_10', 'validation_ndcg_at_10', 'test_recall_at_10', 'test_ndcg_at_10'])
            writer.writerows(csv_rows)
    text = '# Corrected-backbone comparison\n\nSeed ' + str(args.seed) + '. Uniform-control row reuses the baseline checkpoint.\n\n' + '\n\n'.join(tables) + '\n'
    (args.output / 'comparison.md').write_text(text)
    (args.output / 'comparison.json').write_text(json.dumps(results, indent=2) + '\n')
    print(text)


if __name__ == '__main__':
    main()
