import sys, copy, datetime
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
src,out=sys.argv[1:3]
d=Document(src)
AUTH, DATE = "Claude", datetime.datetime(2026,12,27,12,30).strftime('%Y-%m-%dT%H:%M:%SZ')
P, C, S = ' (', ', ', ' '
CL = ') '
# (key in paragraph, replacement for each " — " in order of appearance in that paragraph)
CASES = [
 ("ventral visual pathway — such as V2", [C, C]),
 ("gradually over time — a phenomenon", [C]),
 ("otherwise stable conditions — in effect", [C]),
 ("relationships between stimuli — and the information", [P, CL]),
 ("circuit mechanisms — such as Hebbian", [C, C]),
 ("population structure — and perceptual behavior", [S, S]),
 ("across the visual hierarchy — not because", [C]),
 ("statistical regularities — such as correlations", [C, C]),
 ("higher-order texture statistics — capturing", [P, CL]),
 ("complementary encoding models — a low-level", [P, CL]),
 ("three levels of analysis — single-voxel", [P, '), ']),
 ("selectivity of a voxel — i.e., its tuning shape", [P, CL]),
 ("changes in gain and/or baseline — reflected", [P, CL]),
 ("scale or affine transformation — detected", [P, CL]),
 ("same mechanism — an additive", [P, CL]),
 ("each level of analysis — single-voxel", [P, CL]),
]
nid=[9000]
def mk(tag, **a):
    e=OxmlElement(tag)
    for k,v in a.items(): e.set(qn(k),str(v))
    return e
def tracked_replace(p, start, end, new):
    """replace chars [start,end) of paragraph text by `new` as a tracked change."""
    pos=0
    for r in list(p._p.iter(qn('w:r'))):
        t=r.find(qn('w:t'))
        if t is None or t.text is None: continue
        L=len(t.text); a,b=pos,pos+L; pos=b
        if b<=start or a>=end: continue
        ls,le=max(start,a)-a,min(end,b)-a
        txt=t.text; pre,mid,post=txt[:ls],txt[ls:le],txt[le:]
        rpr=r.find(qn('w:rPr'))
        def run(text, deleted=False):
            nr=mk('w:r')
            if rpr is not None: nr.append(copy.deepcopy(rpr))
            tt=mk('w:delText' if deleted else 'w:t'); tt.text=text
            tt.set('{http://www.w3.org/XML/1998/namespace}space','preserve'); nr.append(tt); return nr
        seq=[]
        if pre: seq.append(run(pre))
        dl=mk('w:del',**{'w:id':nid[0],'w:author':AUTH,'w:date':DATE}); nid[0]+=1; dl.append(run(mid,True)); seq.append(dl)
        if new is not None and start>=a:   # insert once, at the run holding the start
            ins=mk('w:ins',**{'w:id':nid[0],'w:author':AUTH,'w:date':DATE}); nid[0]+=1; ins.append(run(new)); seq.append(ins); new=None
        if post: seq.append(run(post))
        for e in seq: r.addprevious(e)
        r.getparent().remove(r)
        return True
done=0
def ptext(p):
    return ''.join((r.find(qn('w:t')).text or '') for r in p._p.iter(qn('w:r')) if r.find(qn('w:t')) is not None)
for p in d.paragraphs:
    for key,reps in CASES:
        t=ptext(p)
        if key not in t: continue
        idxs=[]; i=t.find(' — ')
        while i>=0: idxs.append(i); i=t.find(' — ',i+1)
        # only dashes at/after the key's start belong to this case
        k0=t.find(key); idxs=[i for i in idxs if i>=k0][:len(reps)]
        for i,rep in sorted(zip(idxs,reps),reverse=True):
            tracked_replace(p,i,i+3,rep); done+=1
print('replaced',done,'remaining',sum(ptext(p).count('—') for p in d.paragraphs))
d.save(out)
