// Builds the report in IEEE conference format (Word) from docs/ieee/blocks.json and figures/.
// Run: node docs/ieee/build_ieee_docx.js   ->  docs/Capstone_report_IEEE.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, BorderStyle, ShadingType, SectionType, LevelFormat, TabStopType, VerticalAlign,
  FrameAnchorType, FrameWrap, HorizontalPositionAlign, VerticalPositionAlign,
  Math: OMath, MathRun, MathFraction, MathRadical,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const blocks = JSON.parse(fs.readFileSync(path.join(__dirname, "blocks.json"), "utf8"));

// ---------- IEEE page geometry (US Letter) ----------
const PAGE = { size: { width: 12240, height: 15840 },
               margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };   // 0.75", 1", 0.625"
const COL_GAP = 360;                                   // 0.25"
const FULL_W = 12240 - 900 - 900;                      // 10440 DXA = 7.25"
const COL_W = (FULL_W - COL_GAP) / 2;                  // 5040 DXA = 3.5"
const FONT = "Times New Roman";

// ---------- inline markup: **bold**, *italic* ----------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), ...base, bold: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), ...base, italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

// ---------- text fixes for the IEEE version ----------
const ROMAN = ["", "I", "II", "III", "IV", "V", "VI"];
function ieeeText(t) {
  return t
    .replace(/\bTable (\d)\b/g, (_, n) => `Table ${ROMAN[+n]}`)
    .replace(/\bFigure (\d)\b/g, "Fig. $1")
    .replace(/\s*\*\(title written from the URL; check it against the article\)\*/, "")
    .replace(/\*\(Complete the author list and pages from the PDF\.\)\*/, "[Author list and pages to be completed.]")
    .replace(/"([^"]*)"/g, "“$1”")
    .replace(/(\w)'(\w)/g, "$1’$2");
}

// ---------- paragraph builders ----------
const body = (t, opts = {}) => new Paragraph({
  children: runs(ieeeText(t)), alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: opts.noIndent ? 0 : 202 }, spacing: { after: 0, line: 240 }, ...opts.para,
});
const h1 = (num, t) => new Paragraph({
  children: [new TextRun({ text: `${num}. ${t}`, smallCaps: true })], alignment: AlignmentType.CENTER,
  spacing: { before: 200, after: 100 }, keepNext: true,
});
const h2 = (letter, t) => new Paragraph({
  children: [new TextRun({ text: `${letter}. ${t}`, italics: true })],
  spacing: { before: 140, after: 70 }, keepNext: true,
});
const note = (t) => new Paragraph({
  children: [new TextRun({ text: t, italics: true, color: "C00000" })],
  alignment: AlignmentType.JUSTIFIED, spacing: { before: 60, after: 60 },
});
const caption = (label, t) => new Paragraph({
  children: [new TextRun({ text: `${label}. `, size: 16 }), ...runs(ieeeText(t), { size: 16 })],
  alignment: AlignmentType.JUSTIFIED, spacing: { before: 60, after: 200 },
});
const tableCaption = (num, t) => [
  new Paragraph({ children: [new TextRun({ text: `Table ${num}`, smallCaps: true, size: 16 })],
                  alignment: AlignmentType.CENTER, spacing: { before: 160, after: 0 }, keepNext: true }),
  new Paragraph({ children: [new TextRun({ text: ieeeText(t).replace(/\.$/, ""), smallCaps: true, size: 16 })],
                  alignment: AlignmentType.CENTER, spacing: { after: 80 }, keepNext: true }),
];

// ---------- figures ----------
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(file, widthIn) {
  const f = path.join(ROOT, "figures", file);
  const { w, h } = pngSize(f);
  const wp = Math.round(widthIn * 96);
  return new Paragraph({
    children: [new ImageRun({ type: "png", data: fs.readFileSync(f),
                              transformation: { width: wp, height: Math.round(wp * h / w) } })],
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
  });
}

// full-width figure that floats to the top of the page (IEEE style), image + caption in one frame
function topFigure(file, widthIn, label, cap) {
  const f = path.join(ROOT, "figures", file);
  const { w, h } = pngSize(f);
  const wp = Math.round(widthIn * 96), hp = Math.round(wp * h / w);
  const frame = { type: "alignment", width: FULL_W, height: Math.round(hp * 15) + 760,
                  anchor: { horizontal: FrameAnchorType.MARGIN, vertical: FrameAnchorType.MARGIN },
                  alignment: { x: HorizontalPositionAlign.CENTER, y: VerticalPositionAlign.TOP },
                  wrap: FrameWrap.NOT_BESIDE, space: { vertical: 160 } };
  return [
    new Paragraph({ frame, alignment: AlignmentType.CENTER, spacing: { after: 40 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width: wp, height: hp } })] }),
    new Paragraph({ frame, alignment: AlignmentType.JUSTIFIED, spacing: { after: 0 },
      children: [new TextRun({ text: `${label}. `, size: 16 }), ...runs(ieeeText(cap), { size: 16 })] }),
  ];
}

// ---------- tables (IEEE style: rules above, below header, and below) ----------
const RULE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function ieeeTable(rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    alignment: AlignmentType.CENTER,
    borders: { top: RULE, bottom: RULE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0, cantSplit: true,
      children: r.map((c, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
        margins: { top: 30, bottom: 30, left: 70, right: 70 },
        borders: ri === 0 ? { bottom: RULE } : {},
        children: [new Paragraph({
          children: runs(ieeeText(c), { size: 16, bold: ri === 0 ? true : undefined }),
          alignment: ci === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: { after: 0 },
        })],
      })),
    })),
  });
}

// ---------- equations (numbered, centred) ----------
const mr = (t) => new MathRun(t);
const frac = (n, d) => new MathFraction({ numerator: [mr(n)], denominator: [mr(d)] });
function eqLine(mathChildren, n) {
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: COL_W / 2 }, { type: TabStopType.RIGHT, position: COL_W }],
    spacing: { before: 60, after: 60 },
    children: [new TextRun("\t"), new OMath({ children: mathChildren }), new TextRun(n ? `\t(${n})` : "")],
  });
}
const EQUATIONS = [
  [mr("Accuracy="), frac("TP+TN", "TP+TN+FP+FN")],
  [mr("Precision="), frac("TP", "TP+FP")],
  [mr("Recall="), frac("TP", "TP+FN")],
  [mr("F1=2∙"), frac("Precision∙Recall", "Precision+Recall")],
  [mr("MCC="), frac("TP∙TN−FP∙FN", "D")],
];
// the MCC denominator is too wide for one column, so it gets its own (unnumbered) line
const MCC_D = [mr("D="), new MathRadical({ children: [mr("(TP+FP)(TP+FN)(TN+FP)(TN+FN)")] })];

// ---------- example-explanation box (Fig. 6) ----------
function examplesBox(items) {
  return new Table({
    width: { size: COL_W, type: WidthType.DXA }, columnWidths: [COL_W], alignment: AlignmentType.CENTER,
    rows: [new TableRow({ cantSplit: true, children: [new TableCell({
      width: { size: COL_W, type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: "F2F2F2", color: "auto" },
      margins: { top: 100, bottom: 100, left: 140, right: 140 },
      borders: { top: RULE, bottom: RULE, left: RULE, right: RULE },
      children: items.map((t, k) => new Paragraph({
        children: runs(ieeeText(t), { size: 16 }), alignment: AlignmentType.JUSTIFIED,
        spacing: { after: k === items.length - 1 ? 0 : 120 } })),
    })] })],
  });
}

// ---------- layout: which notes become which figures, which tables span both columns ----------
const FIGS = {
  1: { file: "fig0_system_diagram.png", width: 3.3, wide: false,
       cap: "Hybrid system. The CNN-LSTM and LightGBM ensemble makes every decision; the LLM only rewrites evidence-based fact sentences, and guardrails check its text before it is shown." },
  2: { file: "fig1_kwh_examples_column.png", width: 3.3, wide: false,
       cap: "Daily use of an honest customer and a labelled thief (first run). Each panel has its own scale. The shaded window is the 4-week period whose removal lowers the LSTM’s theft score the most; the gap is a run of missing readings." },
  3: { file: "fig2_scaling_column.png", width: 2.8, wide: false,
       cap: "Daily readings of the 4,627 training customers after the original column-wise scaling to [−1, 1] (top), where 99.3% fall between −1.00 and −0.95, and after log scaling (bottom). The largest single training reading is 640,000 kWh." },
  4: { file: "fig3_roc.png", width: 3.1, wide: false,
       cap: "ROC curves of the ensemble, CNN-LSTM and LightGBM on the test set (first run). The dot marks the ensemble at its validation-tuned threshold." },
  5: { file: "fig4_confusion.png", width: 2.9, wide: false,
       cap: "Confusion matrix of the ensemble at its validation-tuned threshold (first run, 1,446 test customers)." },
  6: { box: true, cap: "Two explanations written by the narrator, quoted unchanged: a strong flag and a weak flag (excerpt marked […])." },
};
const TABLES = [   // in order of appearance: column widths (DXA), wide = spans both columns
  { widths: [1300, 1060, 820, 600, 640, 620], wide: false },
  { widths: [1480, 1240, 800, 720, 800], wide: false },
  { widths: [2040, 1400, 1400, 1400, 1400, 1400, 1400], wide: true },
  { widths: [1200, 860, 1300, 1680], wide: false, short: true },
  { widths: [1700, 1000, 1200, 1100, 1700, 1850, 1890], wide: true },
];

// ---------- walk the blocks, building sections (1 column for wide items, 2 for body) ----------
const sections = [];
let current = [], currentCols = 1;
function flush(cols) {
  if (current.length) sections.push({ cols: currentCols, children: current });
  current = []; currentCols = cols;
}
function wide(fn) { flush(1); fn(); flush(2); }

// title block (single column)
current.push(new Paragraph({ children: [new TextRun({ text: "Explainable ", size: 48 }),
  new TextRun({ text: "Hybrid LSTM–LLM", size: 48, italics: true }),
  new TextRun({ text: " Electricity Theft Detection", size: 48 })],
  alignment: AlignmentType.CENTER, spacing: { after: 240 } }));
current.push(new Paragraph({ children: [new TextRun({ text: "Bart Casabona", size: 22 })], alignment: AlignmentType.CENTER }));
current.push(new Paragraph({ children: [new TextRun({ text: "State University of New York Polytechnic Institute", size: 20, italics: true })], alignment: AlignmentType.CENTER }));
current.push(new Paragraph({ children: [new TextRun({ text: "Utica, NY 13502, United States", size: 20 })], alignment: AlignmentType.CENTER }));
current.push(new Paragraph({ children: [new TextRun({ text: "casabob@sunypoly.edu", size: 20 })], alignment: AlignmentType.CENTER, spacing: { after: 360 } }));
flush(2);

let h1n = 0, h2n = 0, tableN = 0, eqDone = false, inRefs = false, figNoteN = 0;
for (let k = 0; k < blocks.length; k++) {
  const b = blocks[k];
  if (b.t === "h1") {
    if (b.text === "Abstract") {
      current.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, children: [
        new TextRun({ text: "Abstract", bold: true, italics: true, size: 18 }),
        new TextRun({ text: "—", bold: true, size: 18 }),
        new TextRun({ text: "[Abstract to be added once the results section is final.]", bold: true, size: 18, color: "C00000" })] }));
      current.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 }, children: [
        new TextRun({ text: "Index Terms", bold: true, italics: true, size: 18 }),
        new TextRun({ text: "—electricity theft detection, explainable artificial intelligence, LSTM, LightGBM, large language models, smart meters", bold: true, size: 18 })] }));
      k++;                                   // skip the abstract placeholder note
      continue;
    }
    if (b.text === "References") {
      inRefs = true;
      current.push(new Paragraph({ children: [new TextRun({ text: "References", smallCaps: true })],
        alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 } }));
      continue;
    }
    h1n++; h2n = 0;
    const title = b.text === "Experiments and Results" ? "Experiments and Results" : b.text;
    current.push(h1(ROMAN[h1n], title));
    if (b.text === "Experiments and Results") { h2n++; current.push(h2("A", "Experimental Setup and Metrics")); }
    continue;
  }
  if (b.t === "h2") { h2n++; current.push(h2(String.fromCharCode(64 + h2n), b.text)); continue; }
  if (b.t === "p") {
    if (inRefs) {
      const m = b.text.match(/^\[(\d+)\]\s*(.*)$/);
      current.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 40 },
        indent: { left: 360, hanging: 360 },
        children: [new TextRun({ text: `[${m[1]}]\t`, size: 16 }), ...runs(ieeeText(m[2]), { size: 16 })],
        tabStops: [{ type: TabStopType.LEFT, position: 360 }] }));
      continue;
    }
    const prev = blocks[k - 1] || {};
    const noIndent = ["h1", "h2"].includes(prev.t);
    current.push(body(b.text, { noIndent }));
    continue;
  }
  if (b.t === "ul" || b.t === "ol") {
    for (const it of b.items) current.push(new Paragraph({
      children: runs(ieeeText(it)), alignment: AlignmentType.JUSTIFIED, spacing: { after: 20 },
      numbering: { reference: b.t === "ul" ? "bullets" : `numbers-${k}`, level: 0 } }));
    continue;
  }
  if (b.t === "eq") {
    if (!eqDone) { EQUATIONS.forEach((e, n) => current.push(eqLine(e, n + 1)));
                   current.push(eqLine(MCC_D, null)); eqDone = true; }
    continue;
  }
  if (b.t === "table") {
    const spec = TABLES[tableN++];
    const add = () => { tableCaption(ROMAN[tableN], b.caption).forEach((p) => current.push(p));
                        const rows = spec.short ? b.rows.map((r) => r.map((c) => c
                          .replace(/TinyLlama-1\.1B/g, "TinyLlama").replace(/Qwen2\.5-1\.5B/g, "Qwen")
                          .replace(/^Language model$/, "LLM"))) : b.rows;
                        current.push(ieeeTable(rows, spec.widths));
                        current.push(new Paragraph({ children: [], spacing: { after: 120 } })); };
    spec.wide ? wide(add) : add();
    continue;
  }
  if (b.t === "note") {
    const m = b.text.match(/^\[Figure (\d)/);
    if (m) {
      const n = +m[1], f = FIGS[n];
      if (f.box) continue;                    // Fig. 6 is placed with the example quotes
      if (f.wide) { topFigure(f.file, f.width, `Fig. ${n}`, f.cap).forEach((p) => current.push(p)); continue; }
      current.push(figure(f.file, f.width)); current.push(caption(`Fig. ${n}`, f.cap));
      continue;
    }
    if (b.text.startsWith("[Note: this section is short")) continue;   // drafting note, not paper text
    current.push(note(b.text));
    continue;
  }
  if (b.t === "examples") {
    current.push(new Paragraph({ children: [], spacing: { before: 80 } }));
    current.push(examplesBox(b.items));
    current.push(caption("Fig. 6", FIGS[6].cap));
    continue;
  }
}
flush(2);

// numbering configs: one bullet list style + a restartable numbered list per <ol>
const numbering = { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
  alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] };
blocks.forEach((b, k) => { if (b.t === "ol") numbering.config.push({ reference: `numbers-${k}`, levels: [{
  level: 0, format: LevelFormat.DECIMAL, text: "%1)", alignment: AlignmentType.LEFT,
  style: { paragraph: { indent: { left: 360, hanging: 300 } } } }] }); });

const doc = new Document({
  creator: "Bart Casabona", title: "Explainable Hybrid LSTM–LLM Electricity Theft Detection",
  styles: { default: { document: { run: { font: FONT, size: 20 } } } },
  numbering,
  sections: sections.map((s, i) => ({
    properties: { type: i === 0 ? SectionType.NEXT_PAGE : SectionType.CONTINUOUS, page: PAGE,
                  column: s.cols === 2 ? { count: 2, space: COL_GAP, equalWidth: true } : { count: 1 } },
    children: s.children,
  })),
});
const out = path.join(ROOT, "docs", "Capstone_report_IEEE.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("written", out, "sections:", sections.length); });
