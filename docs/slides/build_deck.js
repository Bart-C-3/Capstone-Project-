// 15-minute capstone deck (16:9). Run: node docs/slides/build_deck.js  ->  docs/slides/Capstone_presentation.pptx
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const SKILL = "/root/.claude/skills/synced/e23e8321-3256-45b4-8d6f-ee57062386ae_4b13e5da-6b99-4397-bbf2-047a2bc226a0/pptx";
const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
const JSZip = require(path.join(require.resolve("pptxgenjs"), "..", "..", "node_modules", "jszip"));

// Google Slides drops pptxgenjs' multi-level category labels (shows 1, 2, 3...) and ignores the data-label
// number format. Rewrite categories as a plain strRef and put the format on the value cache. PowerPoint reads both.
async function fixChartsForGoogle(file, formats) {
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  for (const [name, fmt] of Object.entries(formats)) {
    const part = `ppt/charts/${name}.xml`;
    let xml = await zip.file(part).async("string");
    xml = xml.replace(/<c:multiLvlStrRef>([\s\S]*?)<\/c:multiLvlStrRef>/g, (m, inner) => {
      const f = inner.match(/<c:f>[\s\S]*?<\/c:f>/)[0];
      const cnt = inner.match(/<c:ptCount val="\d+"\/>/)[0];
      const pts = inner.match(/<c:lvl>([\s\S]*?)<\/c:lvl>/)[1];
      return `<c:strRef>${f}<c:strCache>${cnt}${pts}</c:strCache></c:strRef>`;
    });
    xml = xml.replace(/<c:numCache>\s*<c:formatCode>General<\/c:formatCode>/g, `<c:numCache><c:formatCode>${fmt}</c:formatCode>`);
    zip.file(part, xml);
  }
  for (const k of Object.keys(zip.files)) if (zip.files[k].dir) delete zip.files[k];  // no folder entries
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

const THEME = {
  name: "Theft Detection",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F24", lt1: "FFFFFF", dk2: "14324D", lt2: "EEF2F6",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "F2A600",
    accent5: "6A4CE2", accent6: "8A94A6", hlink: "257DE0", folHlink: "6A4CE2",
  },
};
const HEX = THEME.colors;   // for hex-only options (charts)

function pngSize(file) { const b = fs.readFileSync(file); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
async function icon(Comp, hex, px = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size: px }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";                       // 10 x 5.625 in
  pres.author = "Bart Casabona";
  pres.title = "Explainable Hybrid LSTM–LLM Electricity Theft Detection";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "DARK",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.35, w: 8.6, h: 1.6, fontSize: 36, bold: true,
          color: C.background1, align: "center", valign: "middle" }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.1, w: 8.6, h: 1.4, fontSize: 18,
          color: C.background2, align: "center", valign: "top" }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.9, fontSize: 24, bold: true,
          color: C.text2, align: "left", valign: "top", margin: 0 }, text: "" } },
      { text: { text: "Explainable Hybrid LSTM–LLM Electricity Theft Detection", options: { x: 0.5, y: 5.22, w: 6.5, h: 0.25,
          fontSize: 9, color: C.accent6, margin: 0 } } },
    ],
    slideNumber: { x: 9.0, y: 5.2, w: 0.5, h: 0.25, fontSize: 9, color: C.accent6, align: "right" },
  });

  const ic = {
    bolt: await icon(fa.FaBolt, HEX.accent2), flag: await icon(fa.FaFlag, HEX.accent2),
    chart: await icon(fa.FaChartLine, HEX.accent1), search: await icon(fa.FaSearch, HEX.accent1),
    shield: await icon(fa.FaShieldAlt, HEX.accent1), check: await icon(fa.FaCheck, HEX.accent3),
    hash: await icon(fa.FaHashtag, HEX.accent1), tag: await icon(fa.FaTag, HEX.accent1),
    exch: await icon(fa.FaExchangeAlt, HEX.accent1), words: await icon(fa.FaCommentSlash, HEX.accent1),
    doc: await icon(fa.FaFileAlt, HEX.accent6),
  };

  const content = (title, notes) => {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText(title, { placeholder: "title" });
    s.addNotes(notes);
    return s;
  };
  const figure = (s, file, x, y, h, name) => {
    const { w, h: hh } = pngSize(FIG(file));
    const wi = h * w / hh;
    s.addImage({ path: FIG(file), x, y, w: wi, h, altText: name, objectName: name });
    return wi;
  };
  const card = (s, x, y, w, h, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name });
  const iconRow = (s, img, x, y, w, head, body, name) => {
    s.addImage({ data: img, x, y: y + 0.03, w: 0.32, h: 0.32, objectName: `${name}_icon` });
    s.addText([{ text: head, options: { bold: true, color: C.text2, breakLine: true } },
               { text: body, options: { color: C.text1 } }],
      { x: x + 0.5, y, w: w - 0.5, h: 0.95, fontSize: 14, valign: "top", margin: 0, isTextBox: true, objectName: name });
  };

  // 1. Title ------------------------------------------------------------------------------
  {
    const s = pres.addSlide({ masterName: "DARK" });
    s.addText("Explainable Hybrid LSTM–LLM Electricity Theft Detection", { placeholder: "title" });
    s.addText([{ text: "Bart Casabona", options: { breakLine: true } },
               { text: "State University of New York Polytechnic Institute · Capstone Project", options: { fontSize: 14 } }],
      { placeholder: "body" });
    s.addNotes("[0:30] Good morning. My capstone is an electricity theft detector that not only flags suspicious " +
      "customers but explains, in plain English, why each one was flagged. The key idea: the detection models make " +
      "every decision, and a small language model only turns their evidence into a readable explanation.");
  }

  // 2. Problem ----------------------------------------------------------------------------
  {
    const s = content("Electricity theft costs utilities up to $101 billion a year, and flags come with no reason",
      "[1:15] Electricity theft, which utilities call non-technical losses, means tampering with or bypassing meters. " +
      "Forbes put US losses at 1.6 to 6 billion dollars a year and global losses at roughly 89 to 101 billion. It also " +
      "weakens local grids, because utilities plan power using meter data. Smart meters now record daily use, so " +
      "machine-learning detectors can flag suspects. But those models are black boxes: an investigator gets a yes or no " +
      "and no reason, and every site visit costs time and money. That is the gap this project addresses.");
    card(s, 0.5, 1.4, 2.7, 2.15, "stat_us"); card(s, 3.5, 1.4, 2.7, 2.15, "stat_global");
    s.addText([{ text: "$1.6–6B", options: { fontSize: 36, bold: true, color: C.accent2, fontFace: THEME.headFontFace, breakLine: true } },
               { text: "lost to theft each year in the United States", options: { fontSize: 14, color: C.text1 } }],
      { x: 0.65, y: 1.55, w: 2.4, h: 1.85, valign: "top", margin: 0, isTextBox: true, objectName: "stat_us_text" });
    s.addText([{ text: "$89–101B", options: { fontSize: 36, bold: true, color: C.accent2, fontFace: THEME.headFontFace, breakLine: true } },
               { text: "lost each year worldwide", options: { fontSize: 14, color: C.text1 } }],
      { x: 3.65, y: 1.55, w: 2.4, h: 1.85, valign: "top", margin: 0, isTextBox: true, objectName: "stat_global_text" });
    s.addText("Source: D. Plummer, Forbes, Feb. 2025.", { x: 0.5, y: 3.7, w: 5.7, h: 0.3, fontSize: 10, color: C.accent6,
      margin: 0, isTextBox: true, objectName: "source" });
    card(s, 6.5, 1.4, 3.0, 3.55, "blackbox_card");
    s.addImage({ data: ic.flag, x: 6.75, y: 1.65, w: 0.4, h: 0.4, objectName: "flag_icon" });
    s.addText([{ text: "What an investigator gets today", options: { bold: true, color: C.text2, breakLine: true } },
               { text: "A theft / no-theft flag from a black-box model.", options: { breakLine: true } },
               { text: " ", options: { breakLine: true, fontSize: 6 } },
               { text: "No reason, so every costly site visit starts from scratch.", options: {} }],
      { x: 6.75, y: 2.2, w: 2.55, h: 2.55, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true,
        objectName: "blackbox_text" });
    s.addText("Smart meters record daily use, which makes data-driven detection possible.", { x: 0.5, y: 4.2, w: 5.7, h: 0.75,
      fontSize: 14, color: C.text1, italic: true, valign: "top", margin: 0, isTextBox: true, objectName: "smartmeter" });
  }

  // 3. Approach ---------------------------------------------------------------------------
  {
    const s = content("The detector decides; a small language model only explains its evidence",
      "[1:30] Here is the whole system. Two models score each customer. A CNN-LSTM reads the usage curve week by week, " +
      "and LightGBM reads about 60 summary features such as zero-use streaks and missing readings. Their scores are " +
      "averaged, and that average makes the decision. For every flag we pull out evidence: the four-week period that " +
      "most influenced the LSTM, the unusual features behind LightGBM's score, and how strong the flag is. That evidence " +
      "becomes short fact sentences. The language model, Qwen 2.5 with 1.5 billion parameters, only rewrites those facts. " +
      "It never sees raw data and cannot change the decision. Guardrails check every explanation, and if the model fails " +
      "twice, a fixed template writes it instead.");
    figure(s, "fig0_system_diagram.png", 0.6, 1.3, 3.85, "system_diagram");
    iconRow(s, ic.chart, 4.4, 1.45, 5.1, "Two models score every customer",
      "A CNN-LSTM reads the usage curve; LightGBM reads ~60 summary features. Their average decides.", "row_models");
    iconRow(s, ic.search, 4.4, 2.6, 5.1, "Evidence comes from the models",
      "The key 4-week period, the unusual features and the flag’s strength.", "row_evidence");
    iconRow(s, ic.shield, 4.4, 3.75, 5.1, "The LLM rewrites; guardrails check",
      "Qwen2.5-1.5B turns the evidence into plain English. Every number is checked.", "row_llm");
  }

  // 4. Data -------------------------------------------------------------------------------
  {
    const s = content("SGCC data: 42,372 customers, 1,034 days of readings, 8.5% labelled thieves",
      "[1:15] The data is the SGCC dataset from the State Grid Corporation of China: 42,372 customers with daily " +
      "readings over almost three years, of whom 3,615 are labelled thieves. It is messy. Customers miss 260 to 325 days " +
      "on average, and a few meters report up to 800,000 kWh in a day. On the right: an honest customer, and a thief whose " +
      "most suspicious period, right after a ten-month gap, is shaded. One finding: the earlier pipeline kept the honest " +
      "customers with the fewest missing days, so counting missing days alone predicted theft with an AUC of 0.96. " +
      "I switched to a random sample of honest customers so the model cannot take that shortcut.");
    const rows = [
      ["7,230", "customers used: every thief plus an equal random sample of honest customers, split 64/16/20"],
      ["260–325", "missing days per customer on average"],
      ["800,000 kWh", "largest single daily reading, which breaks naive scaling"],
    ];
    rows.forEach(([big, small], k) => {
      card(s, 0.5, 1.4 + k * 1.22, 5.0, 1.05, `data_card_${k}`);
      s.addText([{ text: big, options: { fontSize: 24, bold: true, color: C.accent1, fontFace: THEME.headFontFace, breakLine: true } },
                 { text: small, options: { fontSize: 13, color: C.text1 } }],
        { x: 0.7, y: 1.45 + k * 1.22, w: 4.6, h: 0.95, valign: "middle", margin: 0, isTextBox: true, objectName: `data_text_${k}` });
    });
    figure(s, "fig1_kwh_examples_column.png", 5.85, 1.3, 3.85, "kwh_examples");
  }

  // 5. Why the first LSTM failed ------------------------------------------------------------
  {
    const s = content("The first LSTM flagged every customer because 99.3% of its inputs looked the same",
      "[1:15] The project started from an LSTM built to match a published paper, and it flagged every single customer. " +
      "That gives an F1 of 0.667 on a balanced set, which looks fine, but accuracy was 50 percent. Two causes. First, " +
      "scaling: each day was squeezed into minus one to one, and because of those extreme readings, 99.3 percent of all " +
      "values ended up between minus 1 and minus 0.95, as the top chart shows. The model saw the same number over and " +
      "over. Second, the best model was picked by F1, which rewards flagging everyone. Switching to log scaling, a weekly " +
      "CNN-LSTM, and picking by AUC fixed it.");
    s.addImage({ path: FIG("fig2_scaling.png"), x: 4.75, y: 1.6, w: 4.75, h: 4.75 * 838 / 1969, altText: "scaling", objectName: "scaling" });
    const causes = [
      ["1", "Scaling squashed the data", "99.3% of readings landed between −1.00 and −0.95, so the model saw nearly the same number every day."],
      ["2", "The wrong score picked the model", "Flagging everyone scores F1 0.667 on a 50/50 set, so the broken model looked best."],
    ];
    causes.forEach(([n, head, body], k) => {
      const y = 1.4 + k * 1.45;
      s.addShape(pres.shapes.OVAL, { x: 0.5, y, w: 0.5, h: 0.5, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: `cause_dot_${k}` });
      s.addText(n, { x: 0.5, y, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle",
        margin: 0, isTextBox: true, objectName: `cause_num_${k}` });
      s.addText([{ text: head, options: { bold: true, color: C.text2, breakLine: true } }, { text: body, options: { color: C.text1 } }],
        { x: 1.2, y: y - 0.03, w: 3.25, h: 1.3, fontSize: 14, valign: "top", margin: 0, isTextBox: true, objectName: `cause_text_${k}` });
    });
    card(s, 0.5, 4.2, 9.0, 0.8, "fix_card");
    s.addText([{ text: "Fix: ", options: { bold: true, color: C.accent3 } },
               { text: "log scaling, a weekly CNN-LSTM and model choice by AUC. Result: AUC 0.822.", options: { color: C.text1 } }],
      { x: 0.7, y: 4.25, w: 8.6, h: 0.7, fontSize: 14, valign: "middle", margin: 0, isTextBox: true, objectName: "fix_text" });
  }

  // 6. Published 97% ------------------------------------------------------------------------
  {
    const s = content("The published 97% comes from oversampling before the data was split",
      "[1:15] A 2025 paper reported 97 percent on this dataset with an LSTM. Reading their method, they created synthetic " +
      "thieves to balance the data before splitting it into training and test sets. So 91 percent of the thieves in their " +
      "test set were blends of thieves the model had already trained on. I reproduced their setup exactly, down to the " +
      "15,503 test customers. The same model scores F1 0.937 under their method and 0.729 on a fair split. Even the real " +
      "thieves score higher under their method, because copies of them leaked into training. The 97 percent mostly " +
      "reflects the test setup, not the model.");
    // Listed bottom-to-top (the default bar-chart order), so PowerPoint and Google Slides both show the paper first.
    const labels = ["Fair split (this project)", "Paper’s method, real customers only", "Paper’s method, reproduced", "Paper, as reported"];
    s.addChart(pres.charts.BAR, [
      { name: "Paper’s method", labels, values: [null, 0.857, 0.937, 0.971] },
      { name: "Fair split", labels, values: [0.729, null, null, null] },
    ], {
      x: 0.5, y: 1.35, w: 5.6, h: 3.7, barDir: "bar", barGrouping: "stacked", chartColors: [HEX.accent6, HEX.accent1],
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, valGridLine: { style: "none" },
      catGridLine: { style: "none" }, catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt",
      showValue: true, dataLabelPosition: "inEnd", dataLabelColor: HEX.lt1, dataLabelFontSize: 13, dataLabelFormatCode: "0.000",
      dataLabelFontFace: "+mn-lt", dataLabelFontBold: true, showLegend: false, barGapWidthPct: 60,
      showTitle: true, title: "F1 score, same model", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
      objectName: "protocol_chart",
    });
    card(s, 6.45, 1.4, 3.05, 3.6, "protocol_card");
    s.addText([{ text: "91%", options: { fontSize: 36, bold: true, color: C.accent2, fontFace: THEME.headFontFace, breakLine: true } },
               { text: "of the thieves in the paper’s test set were synthetic blends of thieves the model trained on.", options: { breakLine: true } },
               { text: " ", options: { fontSize: 8, breakLine: true } },
               { text: "Only the order of the steps changed: F1 0.937 vs 0.729.", options: { bold: true, color: C.text2 } }],
      { x: 6.65, y: 1.55, w: 2.7, h: 3.35, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "protocol_text" });
  }

  // 7. Final detector -----------------------------------------------------------------------
  {
    const s = content("Averaging the two models beat the CNN-LSTM alone in all five runs",
      "[1:30] The final detector averages the CNN-LSTM and LightGBM. I trained and tested it five times, each with a " +
      "different random sample of honest customers, a different split and different starting weights. The ensemble scored " +
      "an F1 of 0.764 and an AUC of 0.851 on average, and it beat the CNN-LSTM alone in every one of the five runs. " +
      "LightGBM alone is the weakest model, yet adding it always helped. That suggests the two models make different " +
      "mistakes: one follows the shape of the usage curve, the other looks at summary numbers.");
    s.addChart(pres.charts.BAR, [
      { name: "F1", labels: ["CNN-LSTM", "LightGBM", "Ensemble"], values: [0.740, 0.693, 0.764] },
      { name: "AUC", labels: ["CNN-LSTM", "LightGBM", "Ensemble"], values: [0.832, 0.795, 0.851] },
    ], {
      x: 0.5, y: 1.35, w: 5.8, h: 3.7, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent6, HEX.accent1],
      valAxisMinVal: 0, valAxisMaxVal: 1, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
      catAxisLabelColor: HEX.dk1, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt",
      showValue: true, dataLabelPosition: "outEnd", dataLabelColor: HEX.dk1, dataLabelFontSize: 12, dataLabelFormatCode: "0.000",
      dataLabelFontFace: "+mn-lt", showLegend: true, legendPos: "t", legendFontSize: 12, legendFontFace: "+mn-lt",
      legendColor: HEX.dk1, barGapWidthPct: 70,
      showTitle: true, title: "Average over 5 runs (1,446 real test customers each)", titleFontSize: 12, titleColor: HEX.dk2,
      titleFontFace: "+mn-lt", objectName: "seeds_chart",
    });
    const stats = [["0.764 ± 0.027", "F1 score"], ["0.851 ± 0.014", "AUC"], ["5 of 5", "runs where the ensemble beat the CNN-LSTM alone"]];
    stats.forEach(([big, small], k) => {
      card(s, 6.6, 1.4 + k * 1.22, 2.9, 1.05, `seed_card_${k}`);
      s.addText([{ text: big, options: { fontSize: 22, bold: true, color: C.accent1, fontFace: THEME.headFontFace, breakLine: true } },
                 { text: small, options: { fontSize: 12, color: C.text1 } }],
        { x: 6.8, y: 1.45 + k * 1.22, w: 2.6, h: 0.95, valign: "middle", margin: 0, isTextBox: true, objectName: `seed_text_${k}` });
    });
  }

  // 8. ROC + confusion ---------------------------------------------------------------------
  {
    const s = content("The ensemble catches 84% of thieves, and 70% of its flags are real theft",
      "[1:15] Two views of one run. On the left, the ROC curve: the ensemble, in blue, sits above both single models. " +
      "The dot is the threshold, chosen on validation data only. On the right, what that means in counts: of 723 thieves, " +
      "605 were caught and 118 missed. Of 723 honest customers, 257 were flagged by mistake, so 70 percent of flags are " +
      "real theft. A utility that wants fewer wasted visits can raise the threshold and catch fewer thieves; the " +
      "explanation tells the investigator how strong each flag is.");
    const w1 = figure(s, "fig3_roc.png", 0.5, 1.3, 3.85, "roc");
    figure(s, "fig4_confusion.png", 0.5 + w1 + 0.4, 1.35, 3.75, "confusion");
  }

  // 9. Explanations + guardrails -------------------------------------------------------------
  {
    const s = content("Every explanation is checked against the evidence before anyone reads it",
      "[2:00] Here is a real explanation for a strong flag, written by Qwen. It names the flag's strength, how often flags " +
      "that strong turned out to be theft, the most suspicious period, the warning signs compared with a typical honest " +
      "customer, and it ends by recommending an on-site check. Before anyone sees it, automatic checks run. Every number " +
      "and date must come from the evidence. Each label must carry the right value, which catches a correct number placed " +
      "under the wrong description. Every more-than or less-than claim must be true. Words like 'clearly' or 'high risk' " +
      "are rejected, and the text must state the flag strength and recommend a site visit. If a text fails, the model gets " +
      "one retry with the exact reasons, and after that a fixed template is used. So every explanation shown is faithful.");
    card(s, 0.5, 1.35, 4.6, 3.7, "example_card");
    s.addText([{ text: "Strong flag, score 0.99 (real thief)", options: { bold: true, color: C.text2, fontSize: 14, breakLine: true } },
               { text: " ", options: { fontSize: 5, breakLine: true } },
               { text: "“This customer has been flagged as a possible electricity thief, with a strong score of 99%. In past checks, " +
                       "about 9 in 10 flags this strong were real theft. The most suspicious time was 2014-05-21 to 2014-06-17, when " +
                       "the customer used 63.44 kWh a day, significantly less than their usual 107.37 kWh. The highest daily use was " +
                       "255.37 kWh, much higher than a typical honest customer’s 21.97 kWh. […] These are warning " +
                       "signs, not proof, so someone should check the meter on site.”", options: { italic: true, fontSize: 14 } }],
      { x: 0.7, y: 1.5, w: 4.2, h: 3.4, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "example_text" });
    const checks = [
      [ic.hash, "Numbers and dates must appear in the evidence"],
      [ic.tag, "Each label must carry the right value"],
      [ic.exch, "“More” and “less” claims must be true"],
      [ic.words, "No overclaiming; state the strength and recommend a site visit"],
      [ic.doc, "Fails twice → a fixed template writes it"],
    ];
    checks.forEach(([img, t], k) => {
      const y = 1.4 + k * 0.72;
      s.addImage({ data: img, x: 5.45, y: y + 0.06, w: 0.3, h: 0.3, objectName: `check_icon_${k}` });
      s.addText(t, { x: 5.95, y, w: 3.55, h: 0.62, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true,
        objectName: `check_text_${k}` });
    });
  }

  // 10. TinyLlama vs Qwen ----------------------------------------------------------------------
  {
    const s = content("Qwen put a number under the wrong label in 1 of 12 texts, TinyLlama in 14 of 19",
      "[1:15] Choosing the language model mattered. The project started with TinyLlama, because earlier LLM-based theft " +
      "detection used it. Given raw data, its first version described the data file instead of the customer and even " +
      "invented a New York address. After the fixes, it wrote fluent text, but 14 of its 19 kept explanations put a correct " +
      "number under the wrong label, for example calling the overall average 'the last 90 days'. A reader cannot catch " +
      "that. Qwen 2.5 made that mistake once in 12, so it replaced TinyLlama. Readability also improved, from a grade 13.7 " +
      "reading level in the first version to about grade 8 now.");
    s.addChart(pres.charts.BAR, [
      { name: "Wrong label", labels: ["TinyLlama-1.1B", "Qwen2.5-1.5B"], values: [14 / 19, 1 / 12] },
    ], {
      x: 0.5, y: 1.35, w: 5.4, h: 3.7, barDir: "col", chartColors: [HEX.accent2], valAxisMinVal: 0, valAxisMaxVal: 1,
      valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, catAxisLabelColor: HEX.dk1,
      catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt", showValue: true, dataLabelPosition: "outEnd",
      dataLabelColor: HEX.dk1, dataLabelFontSize: 16, dataLabelFontBold: true, dataLabelFormatCode: "0%",
      dataLabelFontFace: "+mn-lt", showLegend: false, barGapWidthPct: 90,
      showTitle: true, title: "Kept explanations with a number under the wrong label", titleFontSize: 12, titleColor: HEX.dk2,
      titleFontFace: "+mn-lt", objectName: "llm_chart",
    });
    card(s, 6.3, 1.4, 3.2, 1.6, "grade_card");
    s.addText([{ text: "Grade 13.7 → 7.8", options: { fontSize: 24, bold: true, color: C.accent1, fontFace: THEME.headFontFace, breakLine: true } },
               { text: "reading level, first version to final", options: { fontSize: 13, color: C.text1 } }],
      { x: 6.5, y: 1.5, w: 2.85, h: 1.4, valign: "middle", margin: 0, isTextBox: true, objectName: "grade_text" });
    card(s, 6.3, 3.3, 3.2, 1.75, "first_card");
    s.addText([{ text: "First version", options: { bold: true, color: C.text2, breakLine: true } },
               { text: "Given raw data, TinyLlama described the data file and invented a New York address.", options: {} }],
      { x: 6.5, y: 3.4, w: 2.85, h: 1.55, fontSize: 13, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "first_text" });
  }

  // 11. Hard cases ------------------------------------------------------------------------------
  {
    const s = content("Explanations stay honest on borderline flags and false alarms",
      "[1:15] A system that only explains confident cases well is not enough, so I tested three groups of 20: the most " +
      "confident flags, borderline flags just above the threshold, and false alarms where honest customers were flagged. " +
      "Qwen wrote most explanations in every group, 53 of 60 overall, and every final text passed the checks. Weak flags " +
      "are described as weak, with how often such flags were real theft, about 5 in 10. When no single period stands out, " +
      "the explanation says so instead of inventing one.");
    const groups = [["Most confident flags", "20 of 20 real thieves", "18/20"], ["Borderline flags", "5 of 20 real thieves", "16/20"],
                    ["False alarms", "0 of 20 real thieves", "19/20"]];
    groups.forEach(([head, sub, big], k) => {
      const x = 0.5 + k * 3.1;
      card(s, x, 1.4, 2.8, 1.75, `group_card_${k}`);
      s.addText([{ text: head, options: { bold: true, color: C.text2, fontSize: 14, breakLine: true } },
                 { text: sub, options: { fontSize: 12, color: C.text1, breakLine: true } },
                 { text: big, options: { fontSize: 28, bold: true, color: C.accent1, fontFace: THEME.headFontFace, breakLine: true } },
                 { text: "written by Qwen", options: { fontSize: 12, color: C.text1 } }],
        { x: x + 0.2, y: 1.5, w: 2.45, h: 1.55, valign: "top", margin: 0, isTextBox: true, objectName: `group_text_${k}` });
    });
    s.addText([{ text: "Weak flag, score 0.42: ", options: { bold: true, color: C.text2 } },
               { text: "“…it is only a weak flag with a score of 42%. In past checks, about 5 in 10 flags this weak were real theft. " +
                       "No single time period stands out.”", options: { italic: true } }],
      { x: 0.5, y: 3.5, w: 9.0, h: 1.0, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true, objectName: "weak_quote" });
    s.addText("Every final explanation states the flag’s strength and recommends an on-site check.", { x: 0.5, y: 4.55, w: 9.0,
      h: 0.4, fontSize: 14, bold: true, color: C.accent3, margin: 0, isTextBox: true, objectName: "all_pass" });
  }

  // 12. Limitations + next steps ------------------------------------------------------------------
  {
    const s = content("Next steps: test with real investigators and at realistic theft rates",
      "[1:00] Some limits. Missing readings were filled by straight-line interpolation because of compute limits. The " +
      "strength rates were measured on a balanced set, so with realistic theft rates fewer flags would be real theft. Many " +
      "confident flags are very large consumers, which may be a bias in the dataset's labels. And everything uses one " +
      "dataset. Next, I would test the explanations with real investigators, calibrate the strength levels to real theft " +
      "rates, and try other datasets.");
    const cols = [
      ["Limitations", ["Missing days filled by simple interpolation", "Flag-strength rates come from a 50/50 set",
                        "Confident flags lean towards large consumers", "One dataset (SGCC)"]],
      ["Next steps", ["Test explanations with real investigators", "Calibrate flag strength to real theft rates",
                       "Repeat on other utilities’ data"]],
    ];
    cols.forEach(([head, items], k) => {
      const x = 0.5 + k * 4.65;
      card(s, x, 1.4, 4.35, 3.6, `next_card_${k}`);
      s.addText(head, { x: x + 0.25, y: 1.55, w: 3.9, h: 0.45, fontSize: 18, bold: true, color: k ? C.accent3 : C.accent2,
        fontFace: THEME.headFontFace, margin: 0, isTextBox: true, objectName: `next_head_${k}` });
      s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
        { x: x + 0.25, y: 2.1, w: 3.9, h: 2.75, fontSize: 15, color: C.text1, valign: "top", margin: 0, paraSpaceAfter: 8,
          isTextBox: true, objectName: `next_list_${k}` });
    });
  }

  // 13. Close --------------------------------------------------------------------------------------
  {
    const s = pres.addSlide({ masterName: "DARK" });
    s.addText("Questions?", { placeholder: "title" });
    s.addText([{ text: "The models decide. The language model explains, and every explanation is checked.", options: { breakLine: true } },
               { text: "github.com/Bart-C-3/Capstone-Project-", options: { fontSize: 14 } }], { placeholder: "body" });
    s.addNotes("[0:30] To sum up: a detector that reaches an F1 of 0.76 on real customers, an honest look at why a " +
      "published 97 percent does not hold up, and explanations that are checked against the evidence before anyone reads " +
      "them. Thank you. I am happy to take questions.");
  }

  const out = path.join(__dirname, "Capstone_presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  await fixChartsForGoogle(out, { chart1: "0.000", chart2: "0.000", chart3: "0%" });
  console.log("written", out);
})();
