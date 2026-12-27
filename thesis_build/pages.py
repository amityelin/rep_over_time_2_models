import json, re, subprocess, sys
pdf = sys.argv[1]
n = int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', pdf], capture_output=True, text=True).stdout).group(1))
txt = [subprocess.run(['pdftotext', '-f', str(i), '-l', str(i), '-layout', pdf, '-'], capture_output=True, text=True).stdout for i in range(1, n + 1)]
norm = lambda s: re.sub(r'[\s\-‐]+', '', s).lower()
T = [norm(t) for t in txt]
idx = json.load(open('index.json'))
# front matter ends at the abstract page (first page starting with 'Abstract' heading after the lists)
abs_pg = next(i for i, t in enumerate(txt) if t.strip().startswith('Abstract') and i > 2)
body0 = next(i for i in range(abs_pg + 1, n) if txt[i].strip().startswith(idx['heads'][0][1]))
heb0 = max(i for i, t in enumerate(txt) if 'תקציר' in t and i > body0)
out = {'Abstract': 'i', 'Hebrew': 'א'}
cur = body0
for lvl, h in idx['heads']:
    k = norm(h)
    def hit(i):
        for ln in txt[i].splitlines():
            l = norm(ln)
            if l and (l == k or (k.startswith(l) and len(l) >= min(25, len(k)))): return True
        return False
    while cur < heb0 and not hit(cur): cur += 1
    out['H::' + h] = cur - body0 + 1
cur = body0
for num, t in idx['figs']:
    k = norm(f'Figure {num}.')
    while cur < heb0 and not any(norm(ln).startswith(k) and not norm(ln)[len(k):len(k)+1].isdigit() for ln in txt[cur].splitlines()): cur += 1
    out[f'F::{num}'] = cur - body0 + 1
json.dump(out, open('pages.json', 'w'), ensure_ascii=False, indent=0)
print('abstract', abs_pg + 1, 'body', body0 + 1, 'hebrew', heb0 + 1, 'pages', n)
print({k: v for k, v in out.items() if k.startswith('H::')})
print([out[f'F::{i}'] for i in range(1, 24)])
