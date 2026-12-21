"""Parse LCDB summary (fixed width; columns located from the header line)."""
import pandas as pd, re, sys
src = 'data/lcdb/lc_summary_pub.txt'
lines = open(src, encoding='latin-1').read().splitlines()
hi = next(i for i, l in enumerate(lines) if l.startswith('NUMBER'))
hdr = lines[hi]
names = ['NUMBER','NAME','DESIG','FAM','S1','CLASS','S2','F1','DIA','S3','H','B','S4','G','G1','G2','S5','F2','ALBEDO','F3','PERIOD','P_DESC','F4','AMIN','AMAX','U','NOTES','BIN','SAM','SurvA','NEX','PRI']
toks = [(m.start(), m.group()) for m in re.finditer(r'\S+', hdr)]
assert [t for _, t in toks] == ['NUMBER','NAME','DESIG','FAM','S','CLASS','S','F','DIA.','S','H','B','S','G','G1','G2','S','F','ALBEDO','F','PERIOD','P','DESC','F','AMIN','AMAX','U','NOTES','BIN','SAM','SurvA','NEX','PRI'], toks
starts = [s for s, _ in toks]
# merge 'P DESC' into one field
del starts[22]
# fields are left-aligned under headers except numeric ones that may start a bit left; use midpoints
cuts = [0] + [s - 1 for s in starts[1:]] + [10000]
# empirical: number right aligned under NUMBER; use regex-tolerant parse for key numeric fields instead
rows = []
for l in lines[hi + 2:]:
    if not l.strip():
        continue
    f = [l[cuts[i]:cuts[i + 1]].strip() for i in range(len(names))]
    rows.append(f)
d = pd.DataFrame(rows, columns=names)
for c in ['NUMBER','DIA','H','ALBEDO','PERIOD','AMIN','AMAX']:
    d[c] = pd.to_numeric(d[c].str.replace('*','',regex=False).str.strip(), errors='coerce')
d['star'] = [('*' in l[:12]) for l in lines[hi+2:] if l.strip()]
d.to_csv('data/lcdb_summary.csv', index=False)
print(len(d)); print(d.head(12).to_string()); print(d.U.value_counts().head(12))
