"""Build reference.docx: the Word styles pandoc uses for Project_Report.docx."""

import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

HERE = Path(__file__).resolve().parent
ref = HERE / "reference.docx"
subprocess.run(["pandoc", "-o", str(ref), "--print-default-data-file", "reference.docx"], check=True)

doc = Document(ref)
FONT = "Times New Roman"
for st in doc.styles:
    if st.type != 1:  # paragraph and character styles only
        continue
    st.font.name = FONT
    rpr = st.element.get_or_add_rPr()
    rfonts = rpr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts")
    if rfonts is not None:
        for k in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            rfonts.attrib.pop("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}" + k, None)
for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if name in [s.name for s in doc.styles]:
        st = doc.styles[name]
        st.font.size = Pt(12)
        st.paragraph_format.line_spacing = 1.5
        if name != "Compact":
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for name, size in (("Title", 20), ("Subtitle", 14), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 12)):
    st = doc.styles[name]
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.font.italic = False
for name in ("Caption", "Image Caption", "Table Caption"):
    if name in [s.name for s in doc.styles]:
        doc.styles[name].font.size = Pt(10.5)
        doc.styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.save(ref)
print("wrote", ref, file=sys.stderr)
