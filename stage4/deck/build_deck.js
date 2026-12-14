const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/arjunnanduri/.claude/skills/synced/5ab23c2d-ba2b-4bce-b544-585a81ab1ff2_67c59d22-5cdd-4620-b4a3-f702cea70ee5/pptx/scripts/apply_theme.js");

const ASSETS = "/private/tmp/claude-501/-Users-arjunnanduri-Developer-cs180-final-CS180-280/0e9be47d-3f62-4bbc-bd42-516f49c0fafc/scratchpad/deck_assets";

const THEME = {
  name: "Collinearity",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0F172A",
    lt1: "FFFFFF",
    dk2: "1E293B",
    lt2: "F1F5F9",
    accent1: "2563EB",
    accent2: "16A34A",
    accent3: "DC2626",
    accent4: "F59E0B",
    accent5: "0EA5E9",
    accent6: "64748B",
    hlink: "2563EB",
    folHlink: "1E3A8A",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
const C = pres.SchemeColor;

function freshShadow() {
  return { type: "outer", color: "0F172A", opacity: 0.12, blur: 10, offset: 3, angle: 90 };
}

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: THEME.colors.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.55, w: 11.5, h: 1.6,
          fontFace: THEME.headFontFace, fontSize: 40, bold: true, color: C.background1, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.05, w: 11.0, h: 1.3,
          fontFace: THEME.bodyFontFace, fontSize: 17, color: THEME.colors.accent5, align: "left" }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: THEME.colors.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.4, w: 12.33, h: 0.85,
          fontFace: THEME.headFontFace, fontSize: 29, bold: true, color: THEME.colors.dk1, align: "left" }, text: "" } },
    { text: { options: { name: "footer", x: 0.5, y: 7.12, w: 9, h: 0.3, fontFace: THEME.bodyFontFace,
          fontSize: 10, color: THEME.colors.accent6 }, text: "Stage 4 — Collinearity Across Occluders" } },
  ],
  slideNumber: { x: 12.6, y: 7.12, fontFace: THEME.bodyFontFace, fontSize: 10, color: THEME.colors.accent6 },
});

pres.defineSlideMaster({
  title: "DARK_CONTENT",
  background: { color: THEME.colors.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.55, w: 12.33, h: 0.9,
          fontFace: THEME.headFontFace, fontSize: 32, bold: true, color: C.background1, align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.6, y: 7.12, fontFace: THEME.bodyFontFace, fontSize: 10, color: THEME.colors.accent6 },
});

// ================= Slide 1: Title =================
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  s.addText("Collinearity Across Occluders", { placeholder: "title" });
  s.addText(
    [
      { text: "A classical-geometry cue for detecting AI-generated indoor images", options: { breakLine: true, color: THEME.colors.accent5 } },
      { text: "Stage 4 pilot result — COCO-matched dataset, 8,652 images", options: { color: THEME.colors.accent6 } },
    ],
    { placeholder: "body" }
  );
}

// ================= Slide 2: The idea =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("The idea: lines can’t bend", { placeholder: "title" });
  s.addText(
    [
      { text: "A straight 3D edge — baseboard, counter edge, door frame — always projects to a straight 2D line under a pinhole camera.", options: { breakLine: true, bullet: true, paraSpaceAfter: 14 } },
      { text: "If a foreground object occludes the middle of that edge, the two visible pieces must still lie on exactly the same line.", options: { breakLine: true, bullet: true, paraSpaceAfter: 14 } },
      { text: "Hypothesis: real photos resume collinear more precisely than AI images, which don’t track hidden geometry behind objects they paint in.", options: { breakLine: true, bullet: true, paraSpaceAfter: 14 } },
      { text: "No camera calibration, depth, or learned model needed — pure 2D geometry on detected line segments.", options: { breakLine: true, bullet: true, paraSpaceAfter: 14 } },
      { text: "Inspired by (not reproduced from) Sarkar et al., CVPR 2024, “Shadows Don’t Lie and Lines Can’t Bend!”", options: { bullet: true, italic: true, color: THEME.colors.accent6, fontSize: 14 } },
    ],
    { x: 0.5, y: 1.55, w: 6.6, h: 5.2, fontFace: THEME.bodyFontFace, fontSize: 16, color: THEME.colors.dk2, valign: "top", isTextBox: true, margin: 0 }
  );
  s.addImage({ path: `${ASSETS}/idea_diagram.png`, x: 7.35, y: 2.1, w: 5.5, h: 3.85 });
}

// ================= Slide 3: Method pipeline =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Method pipeline: 4 steps per image", { placeholder: "title" });
  s.addShape(pres.ShapeType.roundRect, { x: 0.5, y: 1.35, w: 12.33, h: 0.55, rectRadius: 0.08,
    fill: { color: THEME.colors.lt2 }, line: { type: "none" } });
  s.addText(
    [
      { text: "Declared direction (frozen before any real-data run): ", options: { color: THEME.colors.dk2 } },
      { text: "lower score = predicted real, higher = predicted generated", options: { bold: true, color: THEME.colors.accent3 } },
    ],
    { x: 0.7, y: 1.35, w: 11.9, h: 0.55, fontFace: THEME.bodyFontFace, fontSize: 14, valign: "middle", isTextBox: true, margin: 0 }
  );
  s.addImage({ path: `${ASSETS}/pipeline_overview.png`, x: 0.4, y: 2.15, w: 12.53, h: 4.6 });
}

// ================= Slide 4: Dataset & setup =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Dataset: COCO-matched indoor photos", { placeholder: "title" });

  const stats = [
    ["8,652", "images scored"],
    ["1,424", "caption groups"],
    ["6", "sources: 1 real + 5 generators"],
    ["99.9%", "coverage (≥1 candidate pair)"],
  ];
  const cardW = 2.85, gap = 0.3, startX = 0.5, y = 1.55, h = 1.75;
  stats.forEach((st, i) => {
    const x = startX + i * (cardW + gap);
    s.addShape(pres.ShapeType.roundRect, { x, y, w: cardW, h, rectRadius: 0.08,
      fill: { color: THEME.colors.lt2 }, line: { type: "none" }, shadow: freshShadow() });
    s.addText(st[0], { x, y: y + 0.18, w: cardW, h: 0.9, align: "center", fontFace: THEME.headFontFace,
      fontSize: 34, bold: true, color: THEME.colors.accent1, isTextBox: true, margin: 0 });
    s.addText(st[1], { x: x + 0.15, y: y + 1.05, w: cardW - 0.3, h: 0.6, align: "center",
      fontFace: THEME.bodyFontFace, fontSize: 12.5, color: THEME.colors.dk2, isTextBox: true, margin: 0 });
  });

  s.addText(
    [
      { text: "Real MS COCO photos + Stable Diffusion 2.1, SDXL, SD3, DALL·E 3, and Midjourney v6, all generated from the same captions as the real photos.", options: { breakLine: true, bullet: true, paraSpaceAfter: 12 } },
      { text: "Splits preserved by caption group, so no scene appears on both sides of a split.", options: { breakLine: true, bullet: true, paraSpaceAfter: 12 } },
      { text: "Hyperparameters, primary aggregate, and direction of effect frozen in PROTOCOL_COLLINEARITY.md before this run — never adjusted after seeing results.", options: { bullet: true } },
    ],
    { x: 0.5, y: 3.85, w: 11.8, h: 2.6, fontFace: THEME.bodyFontFace, fontSize: 15.5, color: THEME.colors.dk2, valign: "top", isTextBox: true, margin: 0 }
  );
}

// ================= Slide 5: Headline result =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Headline result: indistinguishable from chance", { placeholder: "title" });

  s.addShape(pres.ShapeType.roundRect, { x: 0.5, y: 1.5, w: 3.9, h: 2.3, rectRadius: 0.1,
    fill: { color: THEME.colors.lt2 }, line: { type: "none" }, shadow: freshShadow() });
  s.addText("0.519", { x: 0.5, y: 1.65, w: 3.9, h: 1.1, align: "center", fontFace: THEME.headFontFace,
    fontSize: 54, bold: true, color: THEME.colors.accent3, isTextBox: true, margin: 0 });
  s.addText("pooled AUROC\n95% CI 0.503–0.534", { x: 0.5, y: 2.75, w: 3.9, h: 0.95, align: "center",
    fontFace: THEME.bodyFontFace, fontSize: 13.5, color: THEME.colors.dk2, isTextBox: true, margin: 0 });

  s.addText("0.500 = chance level", { x: 0.5, y: 4.0, w: 3.9, h: 0.4, align: "center", italic: true,
    fontFace: THEME.bodyFontFace, fontSize: 13, color: THEME.colors.accent6, isTextBox: true, margin: 0 });

  const rows = [
    ["Generator", "AUROC", "95% CI"],
    ["SDXL (best case)", "0.561", "0.542–0.581"],
    ["DALL·E 3", "0.530", "0.510–0.550"],
    ["SD3", "0.518", "0.497–0.539"],
    ["Midjourney", "0.507", "0.487–0.526"],
    ["SD2.1 (backwards)", "0.475", "0.455–0.495"],
  ];
  s.addTable(rows, {
    x: 4.75, y: 1.5, w: 8.1, h: 3.0,
    colW: [3.6, 2.0, 2.5],
    fontFace: THEME.bodyFontFace, fontSize: 13.5, color: THEME.colors.dk2,
    border: { type: "solid", color: THEME.colors.lt2, pt: 1 },
    fill: { color: THEME.colors.lt1 },
    align: "left", valign: "middle",
    rowH: 0.5,
  });
  // header row styling
  s.addShape(pres.ShapeType.rect, { x: 4.75, y: 1.5, w: 8.1, h: 0.5, fill: { color: THEME.colors.dk1 }, line: { type: "none" } });
  s.addText([
    { text: "Generator", options: { x: 0 } },
  ], { x: 4.9, y: 1.5, w: 3.6, h: 0.5, valign: "middle", fontFace: THEME.bodyFontFace, fontSize: 13.5, bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("AUROC", { x: 8.35, y: 1.5, w: 2.0, h: 0.5, valign: "middle", fontFace: THEME.bodyFontFace, fontSize: 13.5, bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("95% CI", { x: 10.35, y: 1.5, w: 2.5, h: 0.5, valign: "middle", fontFace: THEME.bodyFontFace, fontSize: 13.5, bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });

  s.addText(
    [
      { text: "Median and best-single-pair aggregates (secondary) are no better — best-single-pair is actually ", options: { breakLine: false } },
      { text: "anti-correlated", options: { italic: true, bold: true } },
      { text: " with the hypothesis on several generators.", options: {} },
    ],
    { x: 0.5, y: 4.55, w: 12.3, h: 0.7, fontFace: THEME.bodyFontFace, fontSize: 14, color: THEME.colors.dk2, isTextBox: true, margin: 0 }
  );
  s.addText(
    "Illustrative threshold split: accuracy 0.504, precision 0.838 (inflated — base rate of “generated” is 0.833), recall 0.502, balanced accuracy ≈ 0.508.",
    { x: 0.5, y: 5.25, w: 12.3, h: 0.8, fontFace: THEME.bodyFontFace, fontSize: 13, italic: true, color: THEME.colors.accent6, isTextBox: true, margin: 0 }
  );
}

// ================= Slide 6: Confound check =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Why: raw line count explains most of it", { placeholder: "title" });

  const cats = ["DALL·E 3", "Midjourney", "SD2.1", "SD3", "SDXL"];
  const residualVals = [0.530, 0.507, 0.475, 0.518, 0.561];
  const lineCountVals = [0.912, 0.709, 0.488, 0.414, 0.579];

  // Hand-built horizontal bar comparison (not a native chart): pptxgenjs's
  // native charts, including a plain single-series bar, didn't render at all
  // through Keynote's PPTX import during QA, and there was no way to verify
  // real PowerPoint behavior in this environment -- shapes are proven to
  // render correctly on every other slide, so this sidesteps that risk.
  const chartX = 0.5, labelW = 1.35, barX = 0.5 + labelW, barAreaW = 4.5, chartTop = 1.4;
  const barH = 0.3, pairGap = 0.07, groupGap = 0.22;
  const blockH = barH * 2 + pairGap + groupGap;
  const valueToW = (v) => (v / 1.0) * barAreaW;

  const chanceX = barX + valueToW(0.5);
  s.addShape(pres.ShapeType.rect, { x: chanceX, y: chartTop - 0.05, w: 0.016, h: blockH * cats.length + 0.05,
    fill: { color: THEME.colors.accent6 }, line: { type: "none" } });
  s.addText("chance = 0.500", { x: chanceX - 0.75, y: chartTop - 0.38, w: 1.5, h: 0.3, align: "center",
    fontFace: THEME.bodyFontFace, fontSize: 10.5, italic: true, color: THEME.colors.accent6, isTextBox: true, margin: 0 });

  cats.forEach((cat, i) => {
    const yTop = chartTop + i * blockH;
    s.addText(cat, { x: chartX, y: yTop, w: labelW - 0.1, h: barH * 2 + pairGap, valign: "middle",
      align: "right", fontFace: THEME.bodyFontFace, fontSize: 12.5, color: THEME.colors.dk2, isTextBox: true, margin: 0 });

    const rVal = residualVals[i], lVal = lineCountVals[i];
    s.addShape(pres.ShapeType.rect, { x: barX, y: yTop, w: Math.max(valueToW(rVal), 0.05), h: barH,
      fill: { color: THEME.colors.accent1 }, line: { type: "none" } });
    s.addText(rVal.toFixed(3), { x: barX + valueToW(rVal) + 0.08, y: yTop, w: 0.6, h: barH, valign: "middle",
      fontFace: THEME.bodyFontFace, fontSize: 10.5, color: THEME.colors.dk2, isTextBox: true, margin: 0 });

    const yLower = yTop + barH + pairGap;
    s.addShape(pres.ShapeType.rect, { x: barX, y: yLower, w: Math.max(valueToW(lVal), 0.05), h: barH,
      fill: { color: THEME.colors.accent4 }, line: { type: "none" } });
    s.addText(lVal.toFixed(3), { x: barX + valueToW(lVal) + 0.08, y: yLower, w: 0.6, h: barH, valign: "middle",
      fontFace: THEME.bodyFontFace, fontSize: 10.5, bold: true, color: THEME.colors.dk2, isTextBox: true, margin: 0 });
  });

  const legendY = chartTop + cats.length * blockH + 0.15;
  s.addShape(pres.ShapeType.rect, { x: chartX, y: legendY, w: 0.25, h: 0.25, fill: { color: THEME.colors.accent1 }, line: { type: "none" } });
  s.addText("Geometric residual (mean_score)", { x: chartX + 0.35, y: legendY - 0.05, w: 3.2, h: 0.35, valign: "middle",
    fontFace: THEME.bodyFontFace, fontSize: 11.5, color: THEME.colors.dk2, isTextBox: true, margin: 0 });
  s.addShape(pres.ShapeType.rect, { x: chartX, y: legendY + 0.4, w: 0.25, h: 0.25, fill: { color: THEME.colors.accent4 }, line: { type: "none" } });
  s.addText("Raw line count (confound)", { x: chartX + 0.35, y: legendY + 0.35, w: 3.2, h: 0.35, valign: "middle",
    fontFace: THEME.bodyFontFace, fontSize: 11.5, bold: true, color: THEME.colors.dk2, isTextBox: true, margin: 0 });

  s.addText(
    [
      { text: "Mandatory check (per spec): does raw line/pair count alone predict real vs. fake, with zero geometry?", options: { breakLine: true, bullet: true, paraSpaceAfter: 13 } },
      { text: "DALL·E 3: line count alone hits AUROC 0.912 — far stronger than the geometric residual’s 0.530 on the same images.", options: { breakLine: true, bullet: true, paraSpaceAfter: 13 } },
      { text: "Whatever separates real from DALL·E 3 / Midjourney is scene complexity, not whether lines resume collinear.", options: { breakLine: true, bullet: true, paraSpaceAfter: 13 } },
      { text: "Matches the literature: Sarkar et al. found a no-geometry segment-stats classifier gets AUC 0.58–0.75.", options: { bullet: true, color: THEME.colors.accent6, italic: true, fontSize: 13.5 } },
    ],
    { x: 7.85, y: 1.5, w: 4.95, h: 4.9, fontFace: THEME.bodyFontFace, fontSize: 14.5, color: THEME.colors.dk2, valign: "top", isTextBox: true, margin: 0 }
  );
}

function exampleRow(slide, items, badgeColor) {
  const cardW = 3.84, gap = 0.4, startX = 0.5, imgY = 1.5;
  items.forEach((it, i) => {
    const x = startX + i * (cardW + gap);
    slide.addImage({ path: it.img, x, y: imgY, w: cardW, h: cardW });
    slide.addShape(pres.ShapeType.roundRect, { x: x, y: imgY + cardW + 0.12, w: cardW, h: 1.35, rectRadius: 0.06,
      fill: { color: THEME.colors.lt2 }, line: { type: "none" } });
    slide.addText(
      [
        { text: `${it.tag}  ·  score ${it.score}`, options: { breakLine: true, bold: true, color: badgeColor, fontSize: 12.5 } },
        { text: it.caption, options: { fontSize: 12, color: THEME.colors.dk2 } },
      ],
      { x: x + 0.15, y: imgY + cardW + 0.2, w: cardW - 0.3, h: 1.2, valign: "top", fontFace: THEME.bodyFontFace, isTextBox: true, margin: 0 }
    );
  });
}

// ================= Slide 7: When it works =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("When it works", { placeholder: "title" });
  exampleRow(s, [
    { img: `${ASSETS}/works_real.png`, tag: "REAL, correct", score: "0.242",
      caption: "A toilet-tank edge resumes cleanly collinear across the frame crop." },
    { img: `${ASSETS}/works_sd21.png`, tag: "SD2.1, correct", score: "0.957",
      caption: "The mirror edge is visibly offset across the faucet occlusion — exactly the failure mode targeted." },
    { img: `${ASSETS}/works_sdxl.png`, tag: "SDXL, correct", score: "0.749",
      caption: "Correct label, shaky reason: the matched pair spans an unrelated towel edge and the faucet base." },
  ], THEME.colors.accent2);
}

// ================= Slide 8: When it fails (real photos) =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("When it fails — real photos flagged as fake", { placeholder: "title" });
  exampleRow(s, [
    { img: `${ASSETS}/fails_real_1.png`, tag: "REAL, false positive", score: "0.781",
      caption: "Likely lens distortion bending nominally-straight wall/ceiling edges." },
    { img: `${ASSETS}/fails_real_2.png`, tag: "REAL, false positive", score: "0.703",
      caption: "Coincidental match between the toilet rim and a cabinet panel edge — not a real occlusion." },
    { img: `${ASSETS}/fails_real_3.png`, tag: "REAL, false positive", score: "0.702",
      caption: "A shelf edge and a far shower-door edge align by chance across the whole room." },
  ], THEME.colors.accent3);
}

// ================= Slide 9: When it fails (generated photos) =================
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("When it fails — generated photos flagged as real", { placeholder: "title" });
  exampleRow(s, [
    { img: `${ASSETS}/fails_sd21.png`, tag: "SD2.1, false negative", score: "0.167",
      caption: "A plain tiled bathroom has nothing geometrically wrong to catch." },
    { img: `${ASSETS}/fails_midjourney.png`, tag: "Midjourney, false negative", score: "0.171",
      caption: "Symmetric doorframe edges are rendered cleanly collinear." },
    { img: `${ASSETS}/fails_sd3.png`, tag: "SD3, false negative", score: "0.182",
      caption: "The window-latch occlusion is rendered with genuinely correct hidden geometry." },
  ], THEME.colors.accent3);
}

// ================= Slide 10: Conclusion =================
{
  const s = pres.addSlide({ masterName: "DARK_CONTENT" });
  s.addText("Not usable as a standalone detector", { placeholder: "title" });
  s.addText(
    [
      { text: "Pooled AUROC 0.519 is within noise of chance — this v1 geometric cue does not separate real from generated indoor photos on this dataset.", options: { breakLine: true, bullet: true, paraSpaceAfter: 16 } },
      { text: "The one generator where it looked promising (DALL·E 3) is explained by a line-count confound, not geometry.", options: { breakLine: true, bullet: true, paraSpaceAfter: 16 } },
      { text: "Failure modes are diverse: lens distortion, coincidental cross-room alignments, and generators that simply render clean, regular architecture.", options: { breakLine: true, bullet: true, paraSpaceAfter: 16 } },
      { text: "Per the spec’s own contingency: try the v2 object-aware occluder filter, or pivot this method slot to single-view-metrology / specular-highlight.", options: { breakLine: true, bullet: true, paraSpaceAfter: 16 } },
      { text: "Decision needed from the team before investing further in this method.", options: { bullet: true, bold: true, color: THEME.colors.accent5 } },
    ],
    { x: 0.9, y: 1.85, w: 11.3, h: 5.0, fontFace: THEME.bodyFontFace, fontSize: 18, color: "FFFFFF", valign: "top", isTextBox: true, margin: 0 }
  );
}

(async () => {
  await pres.writeFile({ fileName: "/private/tmp/claude-501/-Users-arjunnanduri-Developer-cs180-final-CS180-280/0e9be47d-3f62-4bbc-bd42-516f49c0fafc/scratchpad/deck/collinearity_result.pptx" });
  await applyTheme("/private/tmp/claude-501/-Users-arjunnanduri-Developer-cs180-final-CS180-280/0e9be47d-3f62-4bbc-bd42-516f49c0fafc/scratchpad/deck/collinearity_result.pptx", THEME);
  console.log("done");
})();
