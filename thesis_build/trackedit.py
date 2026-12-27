"""Tracked-change text edits for the thesis docx. usage: from trackedit import TE"""
import copy, datetime
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
class TE:
    def __init__(self, path, author="Claude"):
        self.d = Document(path); self.author = author
        self.date = datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'); self.nid = 9000
    def mk(self, tag, **a):
        e = OxmlElement(tag)
        for k, v in a.items(): e.set(qn(k), str(v))
        return e
    @staticmethod
    def text(p):
        return ''.join((r.find(qn('w:t')).text or '') for r in p._p.iter(qn('w:r')) if r.find(qn('w:t')) is not None)
    def replace_span(self, p, start, end, new):
        pos = 0
        for r in list(p._p.iter(qn('w:r'))):
            t = r.find(qn('w:t'))
            if t is None or t.text is None: continue
            L = len(t.text); a, b = pos, pos + L; pos = b
            if b <= start or a >= end: continue
            ls, le = max(start, a) - a, min(end, b) - a
            pre, mid, post = t.text[:ls], t.text[ls:le], t.text[le:]
            rpr = r.find(qn('w:rPr'))
            def run(s, deleted=False):
                nr = self.mk('w:r')
                if rpr is not None: nr.append(copy.deepcopy(rpr))
                tt = self.mk('w:delText' if deleted else 'w:t'); tt.text = s
                tt.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); nr.append(tt); return nr
            seq = []
            if pre: seq.append(run(pre))
            dl = self.mk('w:del', **{'w:id': self.nid, 'w:author': self.author, 'w:date': self.date}); self.nid += 1
            dl.append(run(mid, True)); seq.append(dl)
            if new is not None and start >= a:
                ins = self.mk('w:ins', **{'w:id': self.nid, 'w:author': self.author, 'w:date': self.date}); self.nid += 1
                ins.append(run(new)); seq.append(ins); new = None
            if post: seq.append(run(post))
            for e in seq: r.addprevious(e)
            r.getparent().remove(r)
    def replace(self, old, new, count=1):
        n = 0
        for p in self.d.paragraphs:
            t = self.text(p); i = t.find(old)
            while i >= 0 and n < count:
                self.replace_span(p, i, i + len(old), new); n += 1
                t = self.text(p); i = t.find(old, i + len(new))
        return n
    def save(self, path): self.d.save(path)
