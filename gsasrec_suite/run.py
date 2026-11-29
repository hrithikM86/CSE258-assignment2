import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from .experiment import ROOT, MODES


def command(*arguments):
    subprocess.run([sys.executable, '-m', 'gsasrec_suite.experiment', *map(str, arguments)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description='Run the complete corrected-backbone SASRec family.')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/gsasrec_suite')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    output = args.output.resolve()
    smoke_output = output.parent / (output.name + '_smoke')
    if output.exists() or smoke_output.exists():
        parser.error('Output or smoke directory already exists. Choose a fresh --output path.')
    # Smoke-check every mode before launching the complete experiment.
    for mode in MODES:
        command('--mode', mode, '--output', smoke_output, '--seed', args.seed, '--epochs', 1, '--max-batches', 2)
    for mode in MODES:
        command('--mode', mode, '--output', output, '--seed', args.seed)
    # Record every selected checkpoint before opening test labels.
    frozen = {}
    for mode in MODES:
        run = output / f'{mode}_seed{args.seed}'
        summary = json.loads((run / 'summary.json').read_text())
        frozen[mode] = dict(summary=summary, checkpoint_sha256=hashlib.sha256((run / 'best.pt').read_bytes()).hexdigest())
    (output / 'frozen_selection.json').write_text(json.dumps(frozen, indent=2) + '\n')
    for mode in MODES:
        command('--checkpoint', output / f'{mode}_seed{args.seed}' / 'best.pt', '--split', 'test')
    subprocess.run([sys.executable, '-m', 'gsasrec_suite.compare', '--output', str(output), '--seed', str(args.seed)], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
