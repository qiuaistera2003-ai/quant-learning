# -*- coding: utf-8 -*-
"""
按《华南理工大学学报（自然科学版）》论文模板排版 Word 文档的工具函数。
模板要求（见 华工学报论文模板.doc）：
  A4；页边距上下 3 cm、左右 2 cm；单倍行距
  中文题目→中图分类号 单栏；正文→参考文献 双栏；英文题目→英文关键词 单栏（连续分节符）
  字号：中文题目 二号宋粗；作者 小四宋；单位 五号宋；摘要/关键词 五号（标签宋粗，内容楷体）
        一级标题 四号楷粗；二级 小四宋粗；三级 五号楷粗；正文 五号宋/Times New Roman
        图表标题 小五宋；表中文字 六号宋；参考文献 小五宋
        英文题目 三号 TNR 粗；英文作者 五号 TNR 斜；英文单位 小五 TNR；英文摘要/关键词 五号 TNR
"""
import re
import copy
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT, WD_BREAK
from docx.oxml import parse_xml, OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor
import latex2mathml.converter
import mathml2omml

# 中文字号 → 磅
SIZE = {"二号": 22, "三号": 16, "四号": 14, "小四": 12, "五号": 10.5, "小五": 9, "六号": 7.5}
SONG, KAI, HEI = "宋体", "楷体", "黑体"
TNR = "Times New Roman"
MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

# 双栏几何：版心 17 cm，栏距 0.7 cm，每栏 8.15 cm
COL_W_CM = (21 - 4 - 0.7) / 2


# ---------------------------------------------------------------------
# 基础：字体
# ---------------------------------------------------------------------
def set_font(run, cn=SONG, en=TNR, size="五号", bold=False, italic=False):
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:cs"), en)
    run.font.size = Pt(SIZE.get(size, size) if isinstance(size, str) else size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    return run


def para_fmt(p, align=None, indent=False, before=0, after=0, hanging=None, keep_next=False):
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if align is not None:
        p.alignment = align
    if indent:
        pf.first_line_indent = Pt(21)       # 首行缩进 2 字（五号）
    if hanging is not None:
        pf.left_indent = Pt(hanging)
        pf.first_line_indent = Pt(-hanging)
    pf.keep_with_next = keep_next
    # 关闭“对齐网格”，避免 Word 自动撑大行距
    ppr = p._element.get_or_add_pPr()
    snap = OxmlElement("w:snapToGrid")
    snap.set(qn("w:val"), "0")
    ppr.append(snap)
    return p


# ---------------------------------------------------------------------
# 公式：LaTeX → MathML → OMML（Word 原生公式，可双击编辑）
# ---------------------------------------------------------------------
def latex_to_omml(latex):
    mml = latex2mathml.converter.convert(latex)
    omml = mathml2omml.convert(mml)
    omml = omml.replace("<m:oMath>", f'<m:oMath xmlns:m="{MATH_NS}">', 1)
    el = parse_xml(omml)
    _fix_accents(el)
    # 公式字体设为 Cambria Math，字号五号
    for r in el.iter(f"{{{MATH_NS}}}r"):
        rpr = OxmlElement("w:rPr")
        rf = OxmlElement("w:rFonts")
        rf.set(qn("w:ascii"), "Cambria Math")
        rf.set(qn("w:hAnsi"), "Cambria Math")
        rpr.append(rf)
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "21")
        rpr.append(sz)
        mrpr = r.find(f"{{{MATH_NS}}}rPr")
        if mrpr is not None:
            mrpr.addnext(rpr)
        else:
            r.insert(0, rpr)
    return el


ACCENT = {"^": "\u0302", "~": "\u0303", "\u02dc": "\u0303", "\u2015": "\u0305", "\u00af": "\u0305",
          "\u203e": "\u0305", "\u2013": "\u0305", "-": "\u0305"}


def _fix_accents(el):
    """mathml2omml 把 \\hat、\\tilde、\\overline 写成“上限”结构，Word 显示不好；改成 OMML 的重音符号 m:acc"""
    M = "{%s}" % MATH_NS
    for lu in list(el.iter(M + "limUpp")):
        lim = lu.find(M + "lim")
        e = lu.find(M + "e")
        txt = "".join(t.text or "" for t in lim.iter(M + "t")) if lim is not None else ""
        if txt not in ACCENT or e is None:
            continue
        acc = OxmlElement("m:acc")
        pr = OxmlElement("m:accPr")
        ch = OxmlElement("m:chr")
        ch.set(qn("m:val"), ACCENT[txt])
        pr.append(ch)
        acc.append(pr)
        acc.append(e)
        lu.addprevious(acc)
        lu.getparent().remove(lu)


def add_rich(p, text, cn=SONG, en=TNR, size="五号", bold=False):
    """
    写入一段带格式的文字：
      $...$   行内公式（LaTeX）
      **...** 加粗
      ^{...}  上标（用于参考文献角标 [1]）
    """
    tokens = re.split(r"(\$[^$]+\$|\*\*[^*]+\*\*|\^\{[^}]+\})", text)
    for tk in tokens:
        if not tk:
            continue
        if tk.startswith("$"):
            p._element.append(latex_to_omml(tk[1:-1]))
        elif tk.startswith("**"):
            set_font(p.add_run(tk[2:-2]), cn, en, size, bold=True)
        elif tk.startswith("^{"):
            r = set_font(p.add_run(tk[2:-1]), cn, en, size, bold=bold)
            r.font.superscript = True
        else:
            set_font(p.add_run(tk), cn, en, size, bold=bold)
    return p


# ---------------------------------------------------------------------
# 文档对象
# ---------------------------------------------------------------------
class Paper:
    def __init__(self):
        self.doc = Document()
        self.eq_no = 0
        self.fig_no = 0
        self.tab_no = 0
        s = self.doc.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.top_margin = s.bottom_margin = Cm(3)
        s.left_margin = s.right_margin = Cm(2)
        s.header_distance = Cm(1.8)
        s.footer_distance = Cm(1.8)
        # 默认样式：五号宋体 / Times New Roman，单倍行距
        st = self.doc.styles["Normal"]
        st.font.name = TNR
        st.font.size = Pt(10.5)
        rpr = st.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        rf.set(qn("w:eastAsia"), SONG)
        st.paragraph_format.space_after = Pt(0)
        st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        self._page_number_footer(s)
        # 删除 python-docx 默认模板里的空段落
        body = self.doc.element.body
        for p in list(body.findall(qn("w:p"))):
            body.remove(p)

    # ---- 页脚页码 ----
    def _page_number_footer(self, section):
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = set_font(p.add_run(), size="小五")
        for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
            if tag:
                fc = OxmlElement("w:fldChar")
                fc.set(qn("w:fldCharType"), tag)
                r._element.append(fc)
            else:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = txt
                r._element.append(it)

    # ---- 分节：单栏 / 双栏 ----
    def new_section(self, cols):
        sec = self.doc.add_section(WD_SECTION.CONTINUOUS)
        sectpr = sec._sectPr
        for c in sectpr.findall(qn("w:cols")):
            sectpr.remove(c)
        c = OxmlElement("w:cols")
        c.set(qn("w:num"), str(cols))
        c.set(qn("w:space"), str(int(0.7 / 2.54 * 1440)))
        sectpr.append(c)
        return sec

    # ---- 前置部分 ----
    def cn_title(self, text):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, after=10.5)
        set_font(p.add_run(text), SONG, TNR, "二号", bold=True)

    def line(self, text, size="五号", cn=SONG, en=TNR, align=WD_ALIGN_PARAGRAPH.CENTER, after=0,
             bold=False, italic=False):
        p = self.doc.add_paragraph()
        para_fmt(p, align, after=after)
        r = set_font(p.add_run(text), cn, en, size, bold=bold, italic=italic)
        return p

    def labeled(self, label, text, label_font=(SONG, TNR), text_font=(KAI, TNR), size="五号", after=0):
        """摘要、关键词：标签宋体加粗，内容楷体"""
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, after=after)
        set_font(p.add_run(label), label_font[0], label_font[1], size, bold=True)
        add_rich(p, text, text_font[0], text_font[1], size)
        return p

    # ---- 标题 ----
    def h1(self, text):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3, keep_next=True)
        set_font(p.add_run(text), KAI, TNR, "四号", bold=True)
        p._element.get_or_add_pPr().append(self._outline(0))

    def h2(self, text):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=3, after=2, keep_next=True)
        set_font(p.add_run(text), SONG, TNR, "小四", bold=True)
        p._element.get_or_add_pPr().append(self._outline(1))

    def h3(self, text):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=2, after=1, keep_next=True)
        set_font(p.add_run(text), KAI, TNR, "五号", bold=True)
        p._element.get_or_add_pPr().append(self._outline(2))

    @staticmethod
    def _outline(level):
        o = OxmlElement("w:outlineLvl")
        o.set(qn("w:val"), str(level))
        return o

    # ---- 正文段落 ----
    def p(self, text, indent=True):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, indent=indent)
        add_rich(p, text)
        return p

    # ---- 编号公式：居中，编号右对齐 ----
    def eq(self, latex, label=None):
        self.eq_no += 1
        p = self.doc.add_paragraph()
        para_fmt(p, before=2, after=2)
        tabs = p.paragraph_format.tab_stops
        tabs.add_tab_stop(Cm(COL_W_CM / 2), WD_TAB_ALIGNMENT.CENTER)
        tabs.add_tab_stop(Cm(COL_W_CM - 0.05), WD_TAB_ALIGNMENT.RIGHT)
        set_font(p.add_run("\t"))
        p._element.append(latex_to_omml(latex))
        set_font(p.add_run(f"\t({self.eq_no})"))
        return self.eq_no

    # ---- 插图 ----
    def fig(self, path, cn, en, width_cm=7.6):
        self.fig_no += 1
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, before=4, keep_next=True)
        p.add_run().add_picture(path, width=Cm(width_cm))
        c1 = self.doc.add_paragraph()
        para_fmt(c1, WD_ALIGN_PARAGRAPH.CENTER, before=2, keep_next=True)
        add_rich(c1, f"图{self.fig_no}　{cn}", SONG, TNR, "小五")
        c2 = self.doc.add_paragraph()
        para_fmt(c2, WD_ALIGN_PARAGRAPH.CENTER, after=4)
        add_rich(c2, f"Fig.{self.fig_no}　{en}", SONG, TNR, "小五")
        return self.fig_no

    # ---- 三线表 ----
    def table(self, cn, en, rows, widths_cm, note=None, header_rows=1):
        self.tab_no += 1
        c1 = self.doc.add_paragraph()
        para_fmt(c1, WD_ALIGN_PARAGRAPH.CENTER, before=4, keep_next=True)
        add_rich(c1, f"表{self.tab_no}　{cn}", SONG, TNR, "小五")
        c2 = self.doc.add_paragraph()
        para_fmt(c2, WD_ALIGN_PARAGRAPH.CENTER, after=2, keep_next=True)
        add_rich(c2, f"Table {self.tab_no}　{en}", SONG, TNR, "小五")

        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        tblpr = t._tbl.tblPr
        # 表格边框：只保留顶线和底线（各 1.5 磅）
        borders = OxmlElement("w:tblBorders")
        for side in ["top", "bottom"]:
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "single")
            b.set(qn("w:sz"), "12")
            b.set(qn("w:color"), "000000")
            borders.append(b)
        for side in ["left", "right", "insideH", "insideV"]:
            b = OxmlElement(f"w:{side}")
            b.set(qn("w:val"), "nil")
            borders.append(b)
        tblpr.append(borders)
        # 单元格边距收窄
        mar = OxmlElement("w:tblCellMar")
        for side in ["left", "right"]:
            m = OxmlElement(f"w:{side}")
            m.set(qn("w:w"), "40")
            m.set(qn("w:type"), "dxa")
            mar.append(m)
        tblpr.append(mar)
        # 固定列宽（Word 看 tcW，Pages/WPS 还看 tblGrid，两处都写）
        lay = OxmlElement("w:tblLayout")
        lay.set(qn("w:type"), "fixed")
        tblpr.append(lay)
        for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(w * 567)))
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Cm(widths_cm[j])
                cp = cell.paragraphs[0]
                # 除最后一行外都“与下段同页”，让 Word 把整张表放在同一栏，不断开
                para_fmt(cp, WD_ALIGN_PARAGRAPH.CENTER, keep_next=(i < len(rows) - 1) or bool(note))
                add_rich(cp, str(val), SONG, TNR, "六号")
                if i == header_rows - 1:     # 表头下的细线（0.75 磅）
                    tcpr = cell._tc.get_or_add_tcPr()
                    tb = OxmlElement("w:tcBorders")
                    b = OxmlElement("w:bottom")
                    b.set(qn("w:val"), "single")
                    b.set(qn("w:sz"), "6")
                    b.set(qn("w:color"), "000000")
                    tb.append(b)
                    tcpr.append(tb)
            # 不允许跨页断行
            trpr = t.rows[i]._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit")
            trpr.append(cs)
        if note:
            n = self.doc.add_paragraph()
            para_fmt(n, WD_ALIGN_PARAGRAPH.JUSTIFY, before=1)
            add_rich(n, note, SONG, TNR, "小五")
        sp = self.doc.add_paragraph()
        para_fmt(sp, after=0)
        set_font(sp.add_run(""), size=4)
        return self.tab_no

    # ---- 参考文献 ----
    def ref_title(self):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, before=6, after=2, keep_next=True)
        set_font(p.add_run("参考文献："), SONG, TNR, "五号", bold=True)

    def ref(self, i, text):
        p = self.doc.add_paragraph()
        para_fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, hanging=18)
        add_rich(p, f"[{i}]　{text}", SONG, TNR, "小五")

    def save(self, path):
        self.doc.save(path)
