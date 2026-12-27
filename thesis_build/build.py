"""Build the Bar-Ilan submission-format thesis (.docx) from the Claude Doc export.
usage: python build.py export.docx out.docx [pages.json]"""
import sys, json, re, copy
from docx import Document
from docx.shared import Pt, Cm, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import content as C

src, out = sys.argv[1], sys.argv[2]
pages = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
d = Document(src)
body = d.element.body
EN, HE = "Times New Roman", "Arial"
TEXT_W = Cm(21 - 2 * 2.5)

def add_tabs(p, tabs):
    ppr = p._p.get_or_add_pPr(); pos = 0
    for i, ch in enumerate(ppr):
        if ch.tag in (qn('w:pStyle'), qn('w:keepNext'), qn('w:keepLines'), qn('w:pageBreakBefore'), qn('w:widowControl'), qn('w:numPr')): pos = i + 1
    ppr.insert(pos, tabs)

def el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items(): e.set(qn(k), str(v))
    return e

def set_run_font(r, size=12, bold=None, italic=None, he=False):
    r.font.name = HE if he else EN; r.font.size = Pt(size)
    rpr = r._r.get_or_add_rPr(); rf = rpr.find(qn('w:rFonts'))
    if rf is None: rf = el('w:rFonts'); rpr.insert(0, rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:eastAsia'): rf.set(qn(a), HE if he else EN)
    rf.set(qn('w:cs'), HE)
    szcs = rpr.find(qn('w:szCs'))
    if szcs is None: szcs = el('w:szCs'); rpr.append(szcs)
    szcs.set(qn('w:val'), str(int(size * 2)))
    if bold is not None:
        r.bold = bold
        if bold and rpr.find(qn('w:bCs')) is None: rpr.append(el('w:bCs'))
    if italic is not None: r.italic = italic
    if he and rpr.find(qn('w:rtl')) is None: rpr.append(el('w:rtl'))

def fmt_par(p, spacing=1.5, align=None, before=0, after=6, he=False):
    pf = p.paragraph_format
    pf.line_spacing = spacing; pf.space_before = Pt(before); pf.space_after = Pt(after)
    if align is not None: p.alignment = align
    if he:
        ppr = p._p.get_or_add_pPr()
        if ppr.find(qn('w:bidi')) is None:
            ps = ppr.find(qn('w:pStyle')); ppr.insert(1 if ps is not None else 0, el('w:bidi'))

# new paragraphs are made at the end of the body and then moved
anchor = [None]
def newp(text='', size=12, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.5,
         before=0, after=6, he=False, style=None):
    p = d.add_paragraph(style=style)
    if text:
        r = p.add_run(text); set_run_font(r, size, bold, italic, he)
    fmt_par(p, spacing, align, before, after, he)
    return p

def place(p, where):  # move paragraph element before `where` (an element) or append before final sectPr
    if where is None:
        body.insert(len(body) - 1, p._p)
    else:
        where.addprevious(p._p)
    return p

def logo_p():
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture('logo.png', width=Cm(4.2)); fmt_par(p, 1.0, before=36, after=0); return p

def place_line(city, year, he=False):
    p = newp(align=WD_ALIGN_PARAGRAPH.LEFT, before=110, after=0, he=he)
    ppr = p._p.get_or_add_pPr(); tabs = el('w:tabs')
    tabs.append(el('w:tab', **{'w:val': 'right', 'w:pos': str(int(TEXT_W / 635))})); add_tabs(p, tabs)
    r = p.add_run(city + '\t' + year); set_run_font(r, 12, he=he); return p

def fld_run(kind, instr=None):
    r = el('w:r')
    if kind == 'instr':
        t = el('w:instrText'); t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); t.text = instr; r.append(t)
    else:
        r.append(el('w:fldChar', **{'w:fldCharType': kind}))
    return r

def wrap_field(paras, instr):
    first, last = paras[0]._p, paras[-1]._p
    ppr = first.find(qn('w:pPr')); pos = 1 if ppr is not None else 0
    for i, r in enumerate([fld_run('begin'), fld_run('instr', ' ' + instr + ' '), fld_run('separate')]):
        first.insert(pos + i, r)
    last.append(fld_run('end'))

def tc_field(p, text):
    ppr = p._p.find(qn('w:pPr')); pos = 1 if ppr is not None else 0
    rs = [fld_run('begin'), fld_run('instr', ' TC "' + text.replace('"', "'") + '" \\f f \\l 1 '), fld_run('end')]
    for i, r in enumerate(rs): p._p.insert(pos + i, r)

def page_break_p():
    p = d.add_paragraph(); p.add_run().add_break(WD_BREAK.PAGE); fmt_par(p, 1.0, after=0); return p

def footer_pg(section, fmt=None, number=True, start=None):
    section.footer.is_linked_to_previous = False
    ft = section.footer
    for pp in ft.paragraphs: pp._p.getparent().remove(pp._p)
    p = ft.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if number:
        r = p.add_run(); fs = el('w:fldSimple', **{'w:instr': 'PAGE'}); rr = el('w:r'); t = el('w:t'); t.text = '1'
        rr.append(t); fs.append(rr); p._p.append(fs)
    sp = section._sectPr
    pg = sp.find(qn('w:pgNumType'))
    if pg is None: pg = el('w:pgNumType'); sp.append(pg)
    if fmt: pg.set(qn('w:fmt'), fmt)
    if start is not None: pg.set(qn('w:start'), str(start))
    section.header.is_linked_to_previous = False

def end_section_here(p):
    """make paragraph p the last paragraph of a section (copy of the body's final sectPr, next page)."""
    final = body.find(qn('w:sectPr'))
    sp = copy.deepcopy(final)
    for ch in list(sp):
        if ch.tag in (qn('w:headerReference'), qn('w:footerReference'), qn('w:pgNumType'), qn('w:titlePg')): sp.remove(ch)
    t = sp.find(qn('w:type'))
    if t is None: t = el('w:type'); sp.insert(0, t)
    t.set(qn('w:val'), 'nextPage')
    p._p.get_or_add_pPr().append(sp)

# ---------------- 0. clean the export ----------------
paras = list(d.paragraphs)
for p in paras[:7]: p._p.getparent().remove(p._p)          # Doc title block, date, name lines
for p in d.paragraphs:                                          # pending deletions accepted in the build
    for s in C.DELETE_SNIPPETS:
        for r in p.runs:
            if s in r.text: r.text = r.text.replace(s, '')
        if s.strip() in p.text:
            for r in p.runs: r.text = r.text.replace(s.strip(), '')

# page geometry
for s in d.sections:
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)

# ---------------- 1. body formatting ----------------
in_refs = False
figs, heads = [], []
for p in d.paragraphs:
    st = p.style.name; txt = p.text.strip()
    has_img = bool(p._p.xpath('.//w:drawing'))
    if st == 'Heading 2' and txt == 'References': in_refs = True
    if st.startswith('Heading'):
        lvl = int(st.split()[-1]); size = {2: 16, 3: 13, 4: 12}.get(lvl, 12)
        for r in p.runs: set_run_font(r, size, True, lvl == 4)
        fmt_par(p, 1.15, WD_ALIGN_PARAGRAPH.LEFT, before=18 if lvl == 2 else 12, after=6)
        p.paragraph_format.keep_with_next = True
        if lvl == 2: p.paragraph_format.page_break_before = True
        if lvl in (2, 3): heads.append((lvl, txt))
        continue
    if has_img:
        for ext in p._p.xpath('.//wp:extent'):
            cx, cy = int(ext.get('cx')), int(ext.get('cy'))
            if cx > TEXT_W:
                f = TEXT_W / cx; ext.set('cx', str(int(TEXT_W))); ext.set('cy', str(int(cy * f)))
                for a in p._p.xpath('.//a:ext'):
                    if a.get('cx') == str(cx): a.set('cx', str(int(TEXT_W))); a.set('cy', str(int(cy * f)))
        fmt_par(p, 1.0, WD_ALIGN_PARAGRAPH.CENTER, before=6, after=4)
        p.paragraph_format.keep_with_next = True
        continue
    m = re.match(r'Figure (\d+)\.\s*(.*?\.)(\s|$)', txt)
    if m and not in_refs:
        for r in p.runs: set_run_font(r, 10)
        fmt_par(p, 1.0, WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=12)
        figs.append((int(m.group(1)), m.group(2)))
        tc_field(p, f"Figure {m.group(1)}. {m.group(2)}")
        continue
    if in_refs:
        continue
    for r in p.runs: set_run_font(r, 12)
    fmt_par(p, 1.5, WD_ALIGN_PARAGRAPH.JUSTIFY, after=6)

# ---------------- 2. references (rebuilt: APA, alphabetical, hanging indent, single spacing) ----------------
ref_head = [p for p in d.paragraphs if p.style.name == 'Heading 2' and p.text.strip() == 'References'][0]
after = ref_head._p.getnext()
while after is not None and after.tag == qn('w:p'):
    nxt = after.getnext(); body.remove(after); after = nxt
last = ref_head
for ref in C.REFERENCES:
    p = newp(align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.0, after=8)
    for i, part in enumerate(ref.split('|')):
        r = p.add_run(part); set_run_font(r, 12, italic=(i % 2 == 1))
    p.paragraph_format.left_indent = Cm(1.27); p.paragraph_format.first_line_indent = Cm(-1.27)
    last._p.addnext(p._p); last = p
refs_last = last

# ---------------- 3. front matter (English) ----------------
first = d.paragraphs[0]._p          # "Background" heading
first_par = d.paragraphs[0]
def front(p): return place(p, first)
def pg(n, key, prefix_dots=True):
    return str(pages.get(key, '00'))

# English title page
front(logo_p())
front(newp("BAR-ILAN UNIVERSITY", 14, True, before=12, after=60))
front(newp(C.TITLE_EN, 18, True, after=50))
front(newp(C.NAME_EN, 16, after=60))
front(newp("Submitted in partial fulfillment of the requirements for the Master's Degree in " + C.UNIT_EN + ", Bar-Ilan University", 14, after=0))
front(place_line("Ramat Gan", C.YEAR_EN, he=False))
front(page_break_p())
# supervisor page
front(newp("This work was carried out under the supervision of", 12, before=200, after=6))
front(newp(C.SUP_EN, 13, True, after=6))
front(newp("The Leslie and Susan Gonda (Goldschmied) Multidisciplinary Brain Research Center, Bar-Ilan University", 12, after=0))
front(page_break_p())

def toc_line(text, num, indent=0, bold=False):
    p = newp(align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.15, after=2)
    p.paragraph_format.left_indent = Cm(indent)
    ppr = p._p.get_or_add_pPr(); tabs = el('w:tabs')
    tabs.append(el('w:tab', **{'w:val': 'right', 'w:leader': 'dot', 'w:pos': str(int(TEXT_W / 635))}))
    add_tabs(p, tabs)
    r = p.add_run(text + '\t' + num); set_run_font(r, 12, bold)
    return p

front(newp("Table of Contents", 16, True, align=WD_ALIGN_PARAGRAPH.LEFT, after=12))
tocp = [front(toc_line("Abstract", pages.get('Abstract', 'i'), 0, True))]
for lvl, t in heads:
    tocp.append(front(toc_line(t, str(pages.get('H::' + t, '00')), 0 if lvl == 2 else 0.6, lvl == 2)))
tocp.append(front(toc_line("תקציר", pages.get('Hebrew', 'א'), 0, True)))
wrap_field(tocp, 'TOC \\o "2-3" \\h \\z \\u')
front(page_break_p())
front(newp("List of Figures", 16, True, align=WD_ALIGN_PARAGRAPH.LEFT, after=12))
lofp = [front(toc_line(f"Figure {n}. {t}", str(pages.get(f'F::{n}', '00')), 0)) for n, t in figs]
wrap_field(lofp, 'TOC \\f f \\h \\z')
front(page_break_p())
front(newp("List of Abbreviations", 16, True, align=WD_ALIGN_PARAGRAPH.LEFT, after=12))
for a, b in C.ABBREV:
    p = newp(align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.15, after=2)
    ppr = p._p.get_or_add_pPr(); tabs = el('w:tabs'); tabs.append(el('w:tab', **{'w:val': 'left', 'w:pos': '2268'})); add_tabs(p, tabs)
    r = p.add_run(a); set_run_font(r, 12, True); r2 = p.add_run('\t' + b); set_run_font(r2, 12)
    front(p)
endA = front(newp('', after=0))           # end of section A (unnumbered)
end_section_here(endA)
# abstract (section B, roman)
ah = front(newp("Abstract", 16, True, align=WD_ALIGN_PARAGRAPH.LEFT, after=12, style='Heading 2'))
for t in C.ABSTRACT_EN:
    front(newp(t, 12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6))
endB = front(newp('', after=0))
end_section_here(endB)
first_par.paragraph_format.page_break_before = False   # section break already starts a new page

# ---------------- 4. back matter (Hebrew) ----------------
endC = newp('', after=0); refs_last._p.addnext(endC._p); end_section_here(endC)
cur = endC
def back(p):
    global cur
    cur._p.addnext(p._p); cur = p; return p
back(newp("תקציר", 16, True, align=WD_ALIGN_PARAGRAPH.RIGHT, after=12, he=True, style='Heading 2'))
for t in C.ABSTRACT_HE:
    back(newp(t, 12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6, he=True))
endD = back(newp('', after=0)); end_section_here(endD)
back(newp("עבודה זו נעשתה בהדרכתו של " + C.SUP_HE, 13, before=200, after=6, he=True))
back(newp("מהיחידה ללימודים בין-תחומיים, המרכז הרב-תחומי לחקר המוח ע\"ש לסלי וסוזן גונדה (גולדשמיד)", 12, after=6, he=True))
back(newp("של אוניברסיטת בר-אילן", 12, after=0, he=True))
back(page_break_p())
back(logo_p())
back(newp("אוניברסיטת בר-אילן", 14, True, before=12, after=60, he=True))
back(newp(C.TITLE_HE, 18, True, after=50, he=True))
back(newp(C.NAME_HE, 16, after=60, he=True))
back(newp("עבודה זו מוגשת כחלק מהדרישות לשם קבלת תואר מוסמך " + C.UNIT_HE + " של אוניברסיטת בר-אילן", 14, after=0, he=True))
back(place_line("רמת גן", C.YEAR_HE, he=True))

# ---------------- 5. sections: page numbering ----------------
secs = d.sections
# A front (none), B abstract (roman), C body (arabic), D Hebrew abstract (Hebrew letters), E Hebrew pages (none)
for s in secs:
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)
footer_pg(secs[0], number=False)
footer_pg(secs[1], 'lowerRoman', start=1)
footer_pg(secs[2], 'decimal', start=1)
footer_pg(secs[3], 'hebrew1', start=1)
footer_pg(secs[4], number=False)
print('sections', len(secs), 'figs', len(figs), 'heads', len(heads))
json.dump({'heads': heads, 'figs': figs}, open('index.json', 'w'), ensure_ascii=False)
d.save(out)
