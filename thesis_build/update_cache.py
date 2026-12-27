import sys, re, json, subprocess
from docx import Document
src,pdf,out=sys.argv[1:4]
d=Document(src)
heads=[(int(p.style.name[-1]),p.text.strip()) for p in d.paragraphs if p.style.name in ('Heading 2','Heading 3') and p.text.strip() not in ('Abstract','תקציר')]
figs=[(int(m.group(1)),m.group(2)) for p in d.paragraphs if '\t' not in p.text for m in [re.match(r'Figure (\d+)\.\s*(.*?\.)(\s|$)',p.text)] if m]
json.dump({'heads':heads,'figs':figs},open('index.json','w'),ensure_ascii=False)
subprocess.run(['python3','/home/claude/thesis_build/pages.py',pdf],check=True,capture_output=True)
pg=json.load(open('pages.json'))
for p in d.paragraphs:
    t=p.text
    if '\t' not in t: continue
    label,num=t.rsplit('\t',1)
    key=None
    m=re.match(r'Figure (\d+)\.',label)
    if m: key=f'F::{m.group(1)}'
    elif 'H::'+label in pg: key='H::'+label
    if key and str(pg[key])!=num:
        r=[x for x in p._p.xpath('.//w:r/w:t') if x.text][-1]
        if r.text.endswith(num): r.text=r.text[:-len(num)]+str(pg[key])
d.save(out); print({k:v for k,v in pg.items() if k.startswith('F::')})
