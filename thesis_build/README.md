Bar-Ilan submission-format build of the thesis.
1. Export the Claude Doc as .docx (export.docx).
2. python build.py export.docx pass1.docx   -> convert to PDF -> python pages.py pass1.pdf  (writes pages.json)
3. python build.py export.docx thesis.docx pages.json -> convert to PDF (page numbers in TOC / list of figures filled)
Format: A4, 2.5 cm margins, Times New Roman 12, 1.5 spacing (references single), English title + supervisor pages,
TOC, list of figures, abbreviations (unnumbered), English abstract (roman), body (arabic), Hebrew abstract (Hebrew letters),
Hebrew supervisor + title pages at the back. content.py holds title pages, abstracts, abbreviations and references.
