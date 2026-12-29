"""Generate supporting run summaries from the three run-level exports in DIR."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


def read_rows(path):
    return [[cell.strip() for cell in line.strip().removesuffix(r'\\').split('&')]
            for line in path.read_text().splitlines() if '&' in line]


def span(values, digits):
    values = list(map(Decimal, values))
    precision = Decimal(1).scaleb(-digits)
    limits = [value.quantize(precision, rounding=ROUND_HALF_UP)
              for value in (min(values), max(values))]
    return '--'.join(str(value) if value else '0' for value in limits)


def export(folder):
    paths, rates, cnn = (read_rows(folder / name)
                         for name in ('paths.tex', 'rates.tex', 'cnn.tex'))
    if (len(paths), len(rates), len(cnn)) != (45, 12, 5):
        raise ValueError('Unexpected number of run-level records')
    models = []
    for model in ('MLP', 'CNN', 'ResNet-18', 'ResNet-20'):
        group = [r for r in paths if r[0] == model]
        b12 = [r[4] for r in group if Decimal(r[4]) > 0]
        b23 = [r[6] for r in group if Decimal(r[6]) > 0]
        models.append((model, len(group), len(b12), len(b23),
                       span(b23, 3), span((r[3] for r in group), 3)))

    sampling = []
    for rate in ('1', '2', '5', '10'):
        group = [r for r in rates if r[1] == rate]
        sampling.append(('ResNet-20' if rate == '1' else '', len(group), rate,
                         span((r[6] for r in group), 2), span((r[8] for r in group), 2)))
    sampling.append(('Plain CNN', len(cnn), '10',
                     span((r[2] for r in cnn), 2), span((r[5] for r in cnn), 2)))
    if any(Decimal(r[9]) for r in rates) or any(Decimal(r[6]) for r in cnn):
        raise ValueError('Nonzero qualifying drawdown in the sampling summary')

    for name, rows in [('paths_summary.tex', models), ('rates_summary.tex', sampling)]:
        lines = [' & '.join(map(str, row)) + r' \\' for row in rows]
        (folder / name).write_text('\n'.join(lines) + '\n')
        print(f'{name} generated from run-level data ({len(rows)} rows).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, metavar='DIR',
                        help='directory with paths.tex, rates.tex and cnn.tex')
    export(parser.parse_args().folder)
