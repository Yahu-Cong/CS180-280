const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("/Users/arjunnanduri/.claude/skills/synced/5ab23c2d-ba2b-4bce-b544-585a81ab1ff2_67c59d22-5cdd-4620-b4a3-f702cea70ee5/pptx/scripts/apply_theme.js");

const THEME = {
  name: "ObjectHeightConsistency",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0F172A", lt1: "FFFFFF", dk2: "1E293B", lt2: "F1F5F9",
    accent1: "2563EB", // method / neutral
    accent2: "16A34A", // works / real
    accent3: "DC2626", // fails / reversed
    accent4: "F59E0B", // confound
    accent5: "0EA5E9", // generated
    accent6: "64748B", // muted
    hlink: "2563EB", folHlink: "64748B",
  },
};

const RESULTS_DIR = "/Users/arjunnanduri/Developer/cs180-final/CS180-280/results/stage5_coco_matched_metrology";
const PIPE_FIG = "/Users/arjunnanduri/Developer/cs180-final/CS180-280/stage5/pipeline_overview.png";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.3 x 7.5
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: THEME.colors.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.7, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: C.background1, align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.3, w: 11.0, h: 1.2, fontSize: 18, color: C.background2, align: "left" }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: THEME.colors.lt1 },
  objects: [
    { rect: { x: 0, y: 0, w: 13.33, h: 0.12, fill: { color: C.accent1 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.9, fontSize: 28, bold: true, color: C.text1, align: "left" }, text: "" } },
    { text: { options: { x: 0.6, y: 7.05, w: 11.0, h: 0.3, fontSize: 10, color: C.text2, align: "left" }, text: "Object-height consistency (single-view metrology) — stage5" } },
    { text: { options: { x: 12.4, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.text2, align: "right" }, text: "" } },
  ],
  slideNumber: { x: 12.6, y: 7.05, fontSize: 10, color: C.text2 },
});

pres.defineSlideMaster({
  title: "DARK_CONTENT",
  background: { color: THEME.colors.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 0.9, fontSize: 28, bold: true, color: C.background1, align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.6, y: 7.05, fontSize: 10, color: C.text2 },
});

// ---------------------------------------------------------------------
// 1. Title
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  s.addText("Object-Height Consistency", { placeholder: "title" });
  s.addText([
    { text: "Single-view metrology as an AI-image detector — and why the signal came out backwards", options: { breakLine: true } },
    { text: "Stage 5 · COCO-matched indoor pilot, 8,652 images", options: { italic: true, color: C.accent6 } },
  ], { placeholder: "body" });
}

// ---------------------------------------------------------------------
// 2. The idea
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("The idea", { placeholder: "title" });
  const bullets = [
    "Every object standing on the floor, plus one horizon line, implies a camera height (Criminisi et al. 2000 cross-ratio).",
    "In a real photo, every object's implied camera height should agree — one camera took the shot.",
    "A generator can draw each object at a locally plausible size without the whole set being consistent with one camera.",
    "Score = how much the implied camera heights disagree, normalized by object-height priors and pixel noise.",
  ];
  s.addText(bullets.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < bullets.length - 1, paraSpaceAfter: 14 } })),
    { x: 0.8, y: 1.6, w: 7.2, h: 4.8, fontSize: 18, color: C.text1, valign: "top" });

  s.addShape(pres.ShapeType.rect, { x: 8.5, y: 1.7, w: 4.1, h: 4.6, fill: { color: C.background2 }, line: { color: C.background2 } });
  s.addText("Declared direction (pre-registered)", { x: 8.8, y: 2.0, w: 3.5, h: 0.4, fontSize: 13, bold: true, color: C.text1 });
  s.addText("Higher dispersion\n= predicted generated", { x: 8.8, y: 2.5, w: 3.5, h: 1.0, fontSize: 16, bold: true, color: C.accent3, align: "center" });
  s.addText("Lower dispersion\n= predicted real", { x: 8.8, y: 3.7, w: 3.5, h: 1.0, fontSize: 16, bold: true, color: C.accent2, align: "center" });
  s.addText("Frozen in PROTOCOL_METROLOGY.md\nbefore any score was computed.", { x: 8.8, y: 4.9, w: 3.5, h: 1.2, fontSize: 11, italic: true, color: C.text2, align: "center" });
}

// ---------------------------------------------------------------------
// 3. Pipeline
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Method pipeline", { placeholder: "title" });
  s.addImage({ path: PIPE_FIG, x: 0.3, y: 1.7, w: 12.7, h: 3.63 });
}

// ---------------------------------------------------------------------
// 4. Dataset
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Dataset", { placeholder: "title" });
  const stats = [
    ["8,652", "images"],
    ["1,424", "caption groups"],
    ["6", "sources (1 real + 5 generators)"],
    ["256×256", "resolution, re-encoded JPEG q95"],
  ];
  stats.forEach((st, i) => {
    const x = 0.8 + i * 3.0;
    s.addText(st[0], { x, y: 2.0, w: 2.8, h: 1.1, fontSize: 44, bold: true, color: C.accent1, align: "center" });
    s.addText(st[1], { x, y: 3.1, w: 2.8, h: 0.6, fontSize: 13, color: C.text2, align: "center" });
  });
  s.addText("Same matched dataset used for the stage4 collinearity pilot.", { x: 0.8, y: 4.4, w: 11.2, h: 0.5, fontSize: 14, italic: true, color: C.accent6 });
}

// ---------------------------------------------------------------------
// 5. Headline result
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "DARK_CONTENT" });
  s.addText("Headline result", { placeholder: "title" });

  s.addText("15.1%", { x: 0.7, y: 1.7, w: 5.6, h: 1.5, fontSize: 60, bold: true, color: C.accent4, align: "center" });
  s.addText("coverage: images reaching N ≥ 2\nvalid floor-standing objects\n(spec's own go/no-go bar: 20%)", { x: 0.7, y: 3.15, w: 5.6, h: 1.3, fontSize: 14, color: C.background2, align: "center" });

  s.addText("0.400", { x: 6.9, y: 1.7, w: 5.6, h: 1.5, fontSize: 60, bold: true, color: C.accent3, align: "center" });
  s.addText("pooled AUROC on scored subset\n95% CI 0.357–0.446 — below chance,\nreversed from the declared direction", { x: 6.9, y: 3.15, w: 5.6, h: 1.3, fontSize: 14, color: C.background2, align: "center" });

  s.addShape(pres.ShapeType.line, { x: 6.65, y: 1.8, w: 0, h: 2.6, line: { color: C.accent6, width: 1, dashType: "dash" } });

  s.addText("Every one of the 5 generators individually falls below 0.5 (range 0.343–0.437). All five, same direction.",
    { x: 0.7, y: 5.0, w: 11.8, h: 0.6, fontSize: 15, italic: true, color: C.background2, align: "center" });
  s.addText("Two detection-pipeline bugs (duplicate detections, a mask that leaked into the background) were found and fixed before this number was computed — fixing them moved pooled AUROC from 0.393 to 0.400. The reversal isn't explained by either bug.",
    { x: 0.7, y: 5.7, w: 11.8, h: 0.8, fontSize: 12, italic: true, color: C.accent6, align: "center" });
}

// ---------------------------------------------------------------------
// 6. Confound check (hand-built shapes, not a native chart)
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Object count alone: a mild confound, not the main story", { placeholder: "title" });

  const rows = [
    { label: "DALL·E 3", geo: 0.386, n: 0.624 },
    { label: "SDXL", geo: 0.419, n: 0.591 },
    { label: "SD2.1", geo: 0.437, n: 0.528 },
    { label: "SD3", geo: 0.415, n: 0.467 },
    { label: "Midjourney", geo: 0.343, n: 0.527 },
  ];
  const chartX = 3.6, chartW = 8.8, maxVal = 1.0;
  const rowH = 0.72, top = 1.65;
  const valToX = (v) => chartX + (v / maxVal) * chartW;

  // chance line at 0.5
  s.addShape(pres.ShapeType.line, { x: valToX(0.5), y: top - 0.25, w: 0, h: rows.length * rowH + 0.1,
    line: { color: C.accent6, width: 1.5, dashType: "dash" } });
  s.addText("chance = 0.5", { x: valToX(0.5) - 0.6, y: top - 0.55, w: 1.3, h: 0.3, fontSize: 10, color: C.accent6, align: "center" });

  rows.forEach((r, i) => {
    const y = top + i * rowH;
    s.addText(r.label, { x: 0.5, y: y + 0.02, w: 3.0, h: 0.6, fontSize: 13, bold: true, color: C.text1, valign: "middle" });

    const barH = 0.22;
    s.addShape(pres.ShapeType.rect, { x: chartX, y: y, w: valToX(r.geo) - chartX, h: barH, fill: { color: C.accent3 }, line: { color: C.accent3 } });
    s.addText(r.geo.toFixed(3), { x: valToX(r.geo) + 0.08, y: y - 0.06, w: 0.7, h: 0.32, fontSize: 10, color: C.accent3, bold: true });

    s.addShape(pres.ShapeType.rect, { x: chartX, y: y + 0.32, w: valToX(r.n) - chartX, h: barH, fill: { color: C.accent4 }, line: { color: C.accent4 } });
    s.addText(r.n.toFixed(3), { x: valToX(r.n) + 0.08, y: y + 0.26, w: 0.7, h: 0.32, fontSize: 10, color: C.accent4, bold: true });
  });

  const legendY = top + rows.length * rowH + 0.15;
  s.addShape(pres.ShapeType.rect, { x: 3.6, y: legendY, w: 0.25, h: 0.2, fill: { color: C.accent3 }, line: { color: C.accent3 } });
  s.addText("geometric dispersion (chi2_nu) AUROC", { x: 3.95, y: legendY - 0.05, w: 3.8, h: 0.3, fontSize: 11, color: C.text1 });
  s.addShape(pres.ShapeType.rect, { x: 8.1, y: legendY, w: 0.25, h: 0.2, fill: { color: C.accent4 }, line: { color: C.accent4 } });
  s.addText("raw object count (N) AUROC", { x: 8.45, y: legendY - 0.05, w: 3.5, h: 0.3, fontSize: 11, color: C.text1 });

  s.addText("Object count gives a real but modest signal (DALL·E 3 highest, 0.624). The geometric score isn't riding on this confound — it's independently, significantly wrong.",
    { x: 0.5, y: 6.35, w: 12.3, h: 0.7, fontSize: 13, italic: true, color: C.accent6 });
}

// ---------------------------------------------------------------------
// 7. Works examples
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("When it works", { placeholder: "title" });

  s.addImage({ path: `${RESULTS_DIR}/examples/works_real_low_score.png`, x: 0.6, y: 1.5, w: 5.6, h: 4.2, sizing: { type: "contain", w: 5.6, h: 4.2 } });
  s.addText([
    { text: "Real — 4 urinals, chi2_nu = 0.00038", options: { bold: true, breakLine: true, color: C.accent2 } },
    { text: "All four imply camera heights within 1cm (0.71–0.73m). One camera, several standardized fixtures — exactly the signature the method targets.", options: {} },
  ], { x: 0.6, y: 5.85, w: 5.6, h: 1.45, fontSize: 12, color: C.text1 });

  s.addImage({ path: `${RESULTS_DIR}/examples/works_generated_high_score.png`, x: 6.9, y: 1.5, w: 5.6, h: 4.2, sizing: { type: "contain", w: 5.6, h: 4.2 } });
  s.addText([
    { text: "SDXL — kitchen with floor debris, chi2_nu = 101.2", options: { bold: true, breakLine: true, color: C.accent3 } },
    { text: "Oven and refrigerator imply wildly different heights (7.8σ apart). Caveat: floor clutter may have thrown off base-point extraction, not necessarily a generator scale error.", options: {} },
  ], { x: 6.9, y: 5.85, w: 5.6, h: 1.45, fontSize: 12, color: C.text1 });
}

// ---------------------------------------------------------------------
// 8. Fails examples
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("When it fails", { placeholder: "title" });

  s.addImage({ path: `${RESULTS_DIR}/examples/fails_real_high_score.png`, x: 0.6, y: 1.5, w: 5.6, h: 4.2, sizing: { type: "contain", w: 5.6, h: 4.2 } });
  s.addText([
    { text: "Real — cluttered bathroom, chi2_nu = 88.5", options: { bold: true, breakLine: true, color: C.accent3 } },
    { text: "Toilet's extracted top point reads 1.70m (should be ~0.75m) — clutter (flowers, dresser, towels) likely confused the base/top extraction. An extraction failure, not a geometry failure.", options: {} },
  ], { x: 0.6, y: 5.85, w: 5.6, h: 1.45, fontSize: 12, color: C.text1 });

  s.addImage({ path: `${RESULTS_DIR}/examples/fails_generated_low_score.png`, x: 6.9, y: 1.5, w: 5.6, h: 4.2, sizing: { type: "contain", w: 5.6, h: 4.2 } });
  s.addText([
    { text: "Midjourney — derelict 2-toilet bathroom, chi2_nu ≈ 0", options: { bold: true, breakLine: true, color: C.accent2 } },
    { text: "Both toilets land at exactly 0.73m implied height. The generator nailed relative scale — nothing geometrically wrong here, even though the scene is clearly AI-generated to a human.", options: {} },
  ], { x: 6.9, y: 5.85, w: 5.6, h: 1.45, fontSize: 12, color: C.text1 });
}

// ---------------------------------------------------------------------
// 9. Conclusion
// ---------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "TITLE_DARK" });
  s.addText("Not usable as-is — and the reversal is the real finding", { placeholder: "title" });
  const bullets = [
    "Coverage (15.1%) is below the spec's own go/no-go threshold — most indoor photos here have only one reference object.",
    "Where it does score, the effect is significantly reversed, consistently across all 5 generators (not noise around chance).",
    "The two \"fails\" examples point at base/top extraction noise — not generator scale errors — as a likely driver of the reversal.",
    "Recommend: investigate the extraction-noise hypothesis before any Sec 4.2 fitted-prior or open-vocab follow-up investment.",
  ];
  s.addText(bullets.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < bullets.length - 1, paraSpaceAfter: 12 } })),
    { placeholder: "body", x: 0.8, y: 2.6, w: 11.5, h: 3.8, fontSize: 17 });
}

(async () => {
  const outFile = path.join(__dirname, "metrology_result.pptx");
  await pres.writeFile({ fileName: outFile });
  await applyTheme(outFile, THEME);
  console.log("wrote", outFile);
})();
