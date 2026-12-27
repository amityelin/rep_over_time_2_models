from docx import Document
from docx.shared import Cm
from PIL import Image
import io, re, sys
U='/mnt/user-data/uploads/'
M={1:'F1_methods/Fig1_encoding_models_SP_vs_TS.png',2:'F1_methods/FigS7_SP_controls_SF_levels_background.png',3:'F1_methods/FigS8_TS_k1_HL_PCs_top_bottom_images.png',
5:'F5_population_drift/Fig_drift_schematic_SP_V1.png',6:'F2_model_validation/FigS1_validation_Henderson.png',7:'F2_model_validation/wholedata_fit_SP_TS_and_higher_order_gain.png',
8:'Downloads--F3_voxel_quality/FigS5_TS_minus_SP_single_session.png',9:'Downloads--F3_voxel_quality/FigS3_voxel_quality.png',10:'Downloads--F3_voxel_quality/FigS4_fit_vs_voxel_quality.png',
11:'F4_single_voxel_drift/SV_SP_TS_cvR2.png',12:'F4_single_voxel_drift/SV_SP_TS_pearson.png',13:'F4_single_voxel_drift/SV_SP_controls_cvR2.png',
14:'F5_population_drift/POP_SP_TS_popsim.png',15:'F5_population_drift/POP_SP_controls_popsim.png',16:'F6_rdm_drift/RDM_SP_TS_rdm_corr_spearman.png',
17:'F6_rdm_drift/RDM_SP_TS_rdm_eucl_spearman.png',18:'F6_rdm_drift/RDM_SP_TS_rdm_corr_rmse.png',19:'F6_rdm_drift/RDM_SP_TS_rdm_eucl_rmse.png',
20:'Downloads--F3_voxel_quality/adjacent_session_fit_SP_TS.png',21:'F7_checks/check_session_quality_summary.png',22:'F7_checks/check_euclidean_scale.png',23:'F8_checks/check_predictor_count.png'}
src,out=sys.argv[1],sys.argv[2]
d=Document(src); body=d.element.body
W, HMAX = Cm(16), Cm(20.5)
EMU=914400
P=d.paragraphs
# 1. replace images
for i,p in enumerate(P):
    blips=p._p.xpath('.//a:blip')
    if not blips or i+1>=len(P): continue
    m=re.match(r'Figure (\d+)\.',P[i+1].text)
    if not m or int(m.group(1)) not in M: continue
    n=int(m.group(1)); rid=blips[0].get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')
    part=p.part.related_parts[rid]; data=open(U+M[n],'rb').read(); part._blob=data
    w,h=Image.open(io.BytesIO(data)).size
    cx=W; cy=int(W*h/w)
    if cy>HMAX: cy=HMAX; cx=int(HMAX*w/h)
    for e in p._p.xpath('.//wp:extent')+p._p.xpath('.//a:ext'):
        e.set('cx',str(int(cx))); e.set('cy',str(int(cy)))
# 2. delete Figure 4 (image + caption + its list-of-figures line)
P=d.paragraphs
for i,p in enumerate(P):
    if p.text.startswith('Figure 4. Cross-session generalization'):
        if '\t' in p.text and not P[i-1]._p.xpath('.//a:blip'):  # list-of-figures entry
            # keep field chars: move any fldChar runs to neighbours before deleting
            for r in p._p.xpath('./w:r[w:fldChar or w:instrText]'):
                (P[i+1]._p if r.xpath('w:fldChar[@w:fldCharType="end"]') else P[i-1]._p).append(r) if False else None
            p._p.getparent().remove(p._p)
        else:
            P[i-1]._p.getparent().remove(P[i-1]._p); p._p.getparent().remove(p._p)
# 3. renumber Figure 5..23 -> 4..22 (text runs and TC instr), skip external refs
ext = re.compile(r'(Henderson|Roth|Merriam|their|et al\.,? \(?\d{4}),?\s*$')
pat = re.compile(r'(Figs?\.|Figure)(\s+)(\d+)((?:\s+and\s+)(\d+))?(?![\dA-Za-z–])')
def renum_para(p):
    runs=p._p.xpath('.//w:r/w:t')
    full=''.join(t.text or '' for t in runs)
    edits=[]
    for m in pat.finditer(full):
        if ext.search(full[max(0,m.start()-40):m.start()]): continue
        for g in (3,5):
            if m.group(g) and int(m.group(g))>=5:
                edits.append((m.start(g),m.end(g),str(int(m.group(g))-1)))
    if not edits: return 0
    # apply edits right-to-left on run texts
    bounds=[]; pos=0
    for t in runs: L=len(t.text or ''); bounds.append((pos,pos+L,t)); pos+=L
    for s,e,new in sorted(edits,reverse=True):
        first=True
        for a,b,t in bounds:
            if b<=s or a>=e: continue
            txt=t.text; ls,le=max(s,a)-a,min(e,b)-a
            t.text=txt[:ls]+(new if first else '')+txt[le:]; first=False
    return len(edits)
n=0
for p in d.paragraphs: n+=renum_para(p)
for it in body.xpath('.//w:instrText'):
    m=re.match(r'( TC "Figure )(\d+)(\..*)',it.text or '')
    if m and int(m.group(2))>=5: it.text=m.group(1)+str(int(m.group(2))-1)+m.group(3)
print('renumbered refs:',n)
# 4. delete List of Abbreviations page
P=d.paragraphs
i=next(k for k,p in enumerate(P) if p.text.strip()=='List of Abbreviations')
j=i+1
while P[j].text.strip(): j+=1           # entries until the empty section-end paragraph
for p in [P[i-1]]+P[i:j]:              # preceding page break + heading + entries
    p._p.getparent().remove(p._p)
d.save(out)
