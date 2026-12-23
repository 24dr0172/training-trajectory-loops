"""Generate follow-up article rows using only the three complete constant-rate groups."""
from pathlib import Path
import csv
from statistics import median
from collections import Counter
ROOT=Path(__file__).resolve().parent
def interval(group,field):
    z=[100*float(r[field]) for r in group]
    return f'{median(z):.2f} [{min(z):.2f}, {max(z):.2f}]'.replace('-',r'\ensuremath{-}')
def main():
    with (ROOT/'epoch_ends.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    with (ROOT/'outcomes.csv').open(newline='') as f:roster=list(csv.DictReader(f))
    assert len(roster)==28 and all(r['status'] in ('complete','failed') for r in roster)
    assert Counter((r['arm'],r['seed']) for r in rows)==Counter((r['arm'],r['seed']) for r in roster if r['status']=='complete' and r['arm']!='plain')
    lines=[]
    for key,label,m,n in [('m99','CNN','0.99',10),('m90','CNN','0.90',10),('resnet','ResNet-20','0.99',3)]:
        group=[r for r in rows if r['arm']==key]
        fields=[label,m,f'{len(group)}/{n}']
        if group:
            fields.extend([sum(int(r['plot_bars'])>0 for r in group),
                           sum(int(r['flag']) for r in group),sum(int(r['large']) for r in group),
                           interval(group,'G'), interval(group,'H')])
        else:fields+=['--']*5
        lines.append(' & '.join(map(str,fields))+r' \\')
    (ROOT/'followup.tex').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
