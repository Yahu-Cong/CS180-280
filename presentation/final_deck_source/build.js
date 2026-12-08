const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require("/Users/arjunnanduri/.claude/skills/synced/5ab23c2d-ba2b-4bce-b544-585a81ab1ff2_67c59d22-5cdd-4620-b4a3-f702cea70ee5/pptx/scripts/apply_theme.js");

const IMG = path.join(__dirname, "img");
const OUT = process.argv[2] || path.join(__dirname, "deck.pptx");

const HEX = {
  ink: "1F2937", ink2: "4B5563", line: "D1D5DB", tint: "F3F4F6",
  teal: "0F766E", gray: "9CA3AF", amber: "B45309", red: "C0392B", blue: "2E75B6", slate: "6B7280",
};
const THEME = {
  name: "CS180 3D Cues",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: "FFFFFF", dk2: HEX.ink2, lt2: HEX.tint,
    accent1: HEX.teal, accent2: HEX.gray, accent3: HEX.amber, accent4: HEX.red, accent5: HEX.blue, accent6: HEX.slate,
    hlink: HEX.teal, folHlink: HEX.slate,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "Can 3D Geometry Expose AI-Generated Images?";
pres.author = "Yahu Cong, Alexander Tsai, Jiankang Chang, Arjun Nanduri";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.2, w: 11.9, h: 1.3, fontSize: 44, bold: true, color: C.text1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 2.6, w: 11.9, h: 0.9, fontSize: 20, color: C.text2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 34, bold: true, color: C.text1, valign: "middle" }, text: "" } },
    { text: { text: "CS 180/280 · Fall 2026 · 3D cues for AI-image detection", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent6 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.slate, align: "right" },
});

// ---------- helpers ----------
function bullets(slide, items, opts) {
  const base = opts.fontSize || 18;
  const runs = items.map((it, i) => {
    const o = { bullet: it.sub ? { indent: 18 } : true, indentLevel: it.sub ? 1 : 0, breakLine: i < items.length - 1,
                fontSize: it.sub ? base - 3 : base, color: it.sub ? C.text2 : C.text1, bold: !!it.bold, paraSpaceAfter: it.sub ? 4 : 10 };
    if (Array.isArray(it.text)) return it.text.map((r, j) => {
      // only the first run carries paragraph options; later runs carry character styling only
      const base = j === 0 ? Object.assign({}, o, { breakLine: false })
                           : { fontSize: o.fontSize, color: o.color, bold: o.bold };
      const ro = Object.assign(base, r.options || {});
      if (j === it.text.length - 1) ro.breakLine = o.breakLine; else delete ro.breakLine;
      return { text: r.text, options: ro };
    });
    return [{ text: it.text, options: o }];
  }).flat();
  slide.addText(runs, Object.assign({ isTextBox: true, valign: "top", margin: 0.05, objectName: "Talking points" }, opts));
}
function caption(slide, text, opts) {
  slide.addText(text, Object.assign({ isTextBox: true, fontSize: 11, color: C.accent6, margin: 0 }, opts));
}
function img(slide, file, x, y, w, h, name) {
  slide.addImage({ path: path.join(IMG, file), x, y, w, h, objectName: name, altText: name });
}
const AX = { catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.ink2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
             dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt",
             catAxisLabelFontSize: 13, valAxisLabelFontSize: 11, dataLabelFontSize: 13, dataLabelColor: HEX.ink, titleFontSize: 14, titleColor: HEX.ink };

// ---------- 1. title ----------
pres.addSection({ title: "Opening" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Opening" });
s.addText("Can 3D Geometry Expose AI-Generated Images?", { placeholder: "title" });
s.addText("Yahu Cong · Alexander Tsai · Jiankang Chang · Arjun Nanduri   |   CS 180/280, Fall 2026", { placeholder: "body" });
{
  const srcs = [["real", "Real photo"], ["sd21", "SD 2.1"], ["sdxl", "SDXL"], ["sd3", "SD 3"], ["dalle3", "DALL·E 3"], ["midjourney", "Midjourney v6"]];
  const w = 1.85, gap = 0.16, x0 = 0.7, y = 4.0;
  srcs.forEach(([k, lab], i) => {
    const x = x0 + i * (w + gap);
    img(s, `c0247_${k}.jpg`, x, y, w, w, `Example ${lab}`);
    s.addText(lab, { isTextBox: true, x, y: y + w + 0.08, w, h: 0.3, fontSize: 13, bold: k === "real", color: k === "real" ? C.accent1 : C.text2, align: "center", margin: 0 });
  });
  caption(s, "Same caption, six sources: “A bathtub is in a bathroom with green tile.” (MS COCOAI)", { x: 0.7, y: 6.35, w: 11.9, h: 0.3 });
}
s.addNotes("Title. Introduce the team. The six images: one real photo and five AI-generated images from the same caption.");

// ---------- 2. question ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Opening" });
s.addText("Looking real is not the same as being physically consistent", { placeholder: "title" });
bullets(s, [
  { text: "AI images now look convincingly real" },
  { text: "A real photo is a camera looking at a real 3D scene" },
  { text: "A generator learns from flat 2D images; nothing forces a consistent 3D scene", sub: true },
  { text: [{ text: "Our question: ", options: { bold: true } }, { text: "can 3D geometry tell real images from AI-generated ones?" }] },
], { x: 0.6, y: 1.5, w: 5.6, h: 3.4 });
{
  const box = (x, y, w, h, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.08, objectName: name });
  box(0.6, 5.05, 5.6, 1.55, "Dataset card");
  s.addText([
    { text: "Data: ", options: { bold: true, color: C.text1 } },
    { text: "8,652 indoor images (MS COCOAI). Each caption has 1 real photo + 5 generators (SD 2.1, SDXL, SD 3, DALL·E 3, Midjourney).", options: { color: C.text1, breakLine: true } },
    { text: "Test set: 1,326 images, split by caption. Score: AUROC (0.5 = guessing, 1.0 = perfect).", options: { color: C.text2 } },
  ], { isTextBox: true, x: 0.8, y: 5.15, w: 5.2, h: 1.35, fontSize: 14, valign: "middle", margin: 0, paraSpaceAfter: 4 });
  img(s, "c0247_real.jpg", 6.7, 1.5, 2.9, 2.9, "Real photo example");
  img(s, "c0247_dalle3.jpg", 9.8, 1.5, 2.9, 2.9, "Generated image example");
  s.addText("Real photo", { isTextBox: true, x: 6.7, y: 4.5, w: 2.9, h: 0.35, fontSize: 16, bold: true, color: C.accent5, align: "center", margin: 0 });
  s.addText("Generated (DALL·E 3)", { isTextBox: true, x: 9.8, y: 4.5, w: 2.9, h: 0.35, fontSize: 16, bold: true, color: C.accent4, align: "center", margin: 0 });
  s.addText("projection of a physical room", { isTextBox: true, x: 6.7, y: 4.85, w: 2.9, h: 0.3, fontSize: 13, color: C.text2, align: "center", margin: 0 });
  s.addText("no scene behind the pixels", { isTextBox: true, x: 9.8, y: 4.85, w: 2.9, h: 0.3, fontSize: 13, color: C.text2, align: "center", margin: 0 });
}
s.addNotes("AI-generated images are getting remarkably good at looking real. But looking real and being physically consistent are two different things. And that got us thinking: can we leverage 3D geometry to distinguish real images from AI-generated ones?");

// ---------- 3. hand-crafted rules ----------
pres.addSection({ title: "Approach" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
s.addText("Five hand-written geometric rules: all near chance", { placeholder: "title" });
s.addText("We first looked for 3D inconsistencies ourselves, one physical rule at a time.", { isTextBox: true, x: 0.6, y: 1.3, w: 12.1, h: 0.45, fontSize: 18, color: C.text2, margin: 0, objectName: "Intro line" });
{
  const rules = [
    ["rule_line.png", "Collinearity across occluders", "Does a line hidden by an object resume on the same straight line?", "0.50", ""],
    ["rule_height.png", "Object-height consistency", "Do objects of known size imply the same camera height?", "0.45", ""],
    ["rule_corner.png", "Wall-corner reprojection", "Do two fitted wall planes meet where the corner appears?", "0.49", ""],
    ["rule_normals.png", "Depth–normal agreement", "Do surface directions from depth and from the image agree?", "0.52", ""],
    ["rule_texture.png", "Texture vs. surface", "Do tiles become a regular grid once the surface is flattened?", "0.59", "*450-image subset"],
  ];
  const w = 2.26, gap = 0.2, y = 1.95, h = 4.3;
  rules.forEach(([file, name, q, auc, note], i) => {
    const x = 0.6 + i * (w + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: C.background1 }, line: { color: HEX.line, width: 1 }, rectRadius: 0.08, objectName: `Rule card ${i + 1}` });
    img(s, file, x + 0.18, y + 0.15, w - 0.36, w - 0.36, `Diagram: ${name}`);
    s.addText(name, { isTextBox: true, x: x + 0.12, y: y + w - 0.15, w: w - 0.24, h: 0.55, fontSize: 14, bold: true, color: C.text1, align: "center", valign: "middle", margin: 0 });
    s.addText(q, { isTextBox: true, x: x + 0.12, y: y + w + 0.4, w: w - 0.24, h: 0.8, fontSize: 12, color: C.text2, align: "center", valign: "top", margin: 0 });
    s.addText([{ text: auc + (note ? "*" : ""), options: { fontSize: 26, bold: true, color: C.accent6, breakLine: true } },
               { text: note ? "test AUROC (" + note.slice(1) + ")" : "test AUROC", options: { fontSize: 10, color: C.accent6 } }],
      { isTextBox: true, x: x + 0.12, y: y + h - 0.85, w: w - 0.24, h: 0.75, align: "center", valign: "bottom", margin: 0 });
  });
}
s.addText([{ text: "None beat guessing (0.50).  ", options: { bold: true, color: C.text1 } },
           { text: "What if the signal is there and we just don't know what to look for?", options: { italic: true, color: C.accent1 } }],
  { isTextBox: true, x: 0.6, y: 6.38, w: 12.1, h: 0.45, fontSize: 18, margin: 0, objectName: "Bridge line" });
s.addNotes("To explore this question, we collected real and AI-generated images of indoor scenes. We started by looking for geometric inconsistencies ourselves. For example, does a straight line continue correctly behind an object? Do the objects in a room imply the same camera height? We designed five such checks. Surprisingly, none performed much better than guessing. But what if the geometric signal is there, and we simply don't know what to look for?");

// ---------- 4. pipeline ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
s.addText("Learning from the 3D world instead of writing rules", { placeholder: "title" });
{
  const y = 1.55, h = 1.7;
  img(s, "c0247_sd3.jpg", 0.6, y, h, h, "Input image");
  caption(s, "Input image", { x: 0.6, y: y + h + 0.08, w: h, h: 0.3, align: "center", fontSize: 13 });
  const steps = [
    ["Reconstruct the 3D scene", "MoGe-2 → point cloud (~65k points), made upright with GeoCalib", C.background2, C.text1],
    ["Pretrained 3D model (frozen)", "Concerto, pretrained on real-world 3D data; never saw a fake image", C.background2, C.text1],
    ["Small linear layer", "the only part we train", C.background2, C.text1],
    ["Real or generated?", "one score per image", C.accent1, C.background1],
  ];
  const bw = 2.25, gap = 0.4; let x = 0.6 + h + gap;
  steps.forEach(([t, d, fill, col], i) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: bw, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.1, objectName: `Step ${i + 1}` });
    s.addText([{ text: t, options: { bold: true, fontSize: 16, color: col, breakLine: true } }, { text: d, options: { fontSize: 13, color: col } }],
      { isTextBox: true, x: x + 0.12, y: y + 0.1, w: bw - 0.24, h: h - 0.2, valign: "middle", align: "center", margin: 0, paraSpaceAfter: 4 });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: x - gap + 0.08, y: y + h / 2 - 0.13, w: gap - 0.16, h: 0.26, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: `Arrow ${i + 1}` });
    x += bw + gap;
  });
}
s.addText("0.89", { isTextBox: true, x: 0.6, y: 3.85, w: 3.2, h: 1.4, fontSize: 80, bold: true, color: C.accent1, margin: 0, valign: "middle" });
s.addText("pooled test AUROC, geometry only (no colour)", { isTextBox: true, x: 0.6, y: 5.25, w: 3.4, h: 0.6, fontSize: 14, color: C.text2, margin: 0, valign: "top" });
bullets(s, [
  { text: "Rebuild the whole 3D scene instead of checking one property at a time" },
  { text: "Hand it to a model that already knows what real 3D spaces look like" },
  { text: [{ text: "Score jumps from ~0.5 (rules) to ", options: {} }, { text: "0.89", options: { bold: true, color: C.accent1 } }] },
  { text: "Per generator: SD 2.1 0.88 · SDXL 0.92 · SD 3 0.84 · DALL·E 3 0.93 · Midjourney 0.87", sub: true },
], { x: 4.4, y: 3.95, w: 8.3, h: 2.8 });
s.addNotes("So we tried something different: instead of checking individual geometric properties, we reconstructed the entire 3D scene from each image. We then fed these scenes into a model pretrained on real-world 3D data. It has never seen a fake image, and we only train a small final layer on top. And here's where things got exciting: our score jumped to 0.89.");

// ---------- 5. controls ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Approach" });
s.addText("Is it really the 3D knowledge? Four checks", { placeholder: "title" });
img(s, "chart_controls.png", 0.5, 1.4, 7.4, 5.1, "Controls chart");
bullets(s, [
  { text: [{ text: "Not just scene size: ", options: { bold: true } }, { text: "depth statistics alone reach only 0.62" }] },
  { text: [{ text: "Pretraining matters: ", options: { bold: true } }, { text: "an untrained copy gets 0.77" }] },
  { text: [{ text: "No photos needed: ", options: { bold: true } }, { text: "a model pretrained on 3D point clouds only gets 0.87" }] },
  { text: [{ text: "Not one tool's quirk: ", options: { bold: true } }, { text: "a different depth model gives the same 0.88" }] },
], { x: 8.2, y: 1.6, w: 4.6, h: 4.9 });
s.addNotes("Without pretraining, the same model performs noticeably worse: 0.77. Simple depth statistics like scene size only get 0.62. A version pretrained on 3D point clouds alone, with no photos at all, still gets 0.87. And when we swapped in a completely different 3D reconstruction tool, we got the same score, 0.88. So it isn't a quirk of one tool: knowledge of the physical world helps detect fake images.");

// ---------- 6. probe ----------
pres.addSection({ title: "Findings" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
s.addText("What is it looking at? The shape of floors and walls", { placeholder: "title" });
s.addText("The experiment: split each image's score across its 3D points and group them by surface (left); delete parts of the 3D scene and re-score (right).", { isTextBox: true, x: 0.6, y: 1.2, w: 12.1, h: 0.4, fontSize: 15, italic: true, color: C.text2, margin: 0, objectName: "Experiment line" });
img(s, "chart_attribution.png", 0.5, 1.75, 5.9, 5.9 * 3.4 / 6.4, "Attribution chart");
caption(s, "All 1,326 test images: each score split exactly over its 3D points, fake minus real.", { x: 0.6, y: 4.9, w: 5.8, h: 0.3 });
bullets(s, [
  { text: [{ text: "Same rooms, different shapes: ", options: { bold: true } }, { text: "real and fake scenes have the same mix of surfaces" }] },
  { text: [{ text: "Not object outlines: ", options: { bold: true } }, { text: "depth edges carry little evidence" }] },
  { text: [{ text: "Walls decide the most: ", options: { bold: true } }, { text: "removing them swings the score toward the other class" }] },
], { x: 0.6, y: 5.25, w: 5.8, h: 1.65, fontSize: 14 });
{
  const x0 = 6.75, sz = 1.65, g = 0.12, bw = sz * 2.9 / 1.9;
  const xs = [x0, x0 + sz + g, x0 + 2 * (sz + g)];
  const heads = ["Image", "Remove patch by patch", "Remove each surface type"];
  heads.forEach((h, k) => s.addText(h, { isTextBox: true, x: xs[k], y: 1.75, w: k === 2 ? bw : sz, h: 0.35, fontSize: 11, bold: true, color: C.text1, align: "center", margin: 0 }));
  const rows = [["sd3", "SD 3 (fake), score +6.0", C.accent4], ["real", "Real photo, score −5.3", C.accent5]];
  rows.forEach(([tag, lab, col], r) => {
    const y = 2.15 + r * (sz + 0.5);
    img(s, `probe_${tag}_photo.png`, xs[0], y, sz, sz, `Example ${lab}`);
    img(s, `probe_${tag}_removal.png`, xs[1], y, sz, sz, `Patch removal map ${lab}`);
    img(s, `probe_${tag}_bars.png`, xs[2], y, bw, sz, `Surface removal ${lab}`);
    s.addText(lab, { isTextBox: true, x: xs[0], y: y + sz + 0.04, w: 2 * sz + g, h: 0.3, fontSize: 13, bold: true, color: col, align: "left", margin: 0 });
  });
  caption(s, "Red: that part pushed the score toward “generated”. Blue: toward “real”. In the fake shower, the back wall carries the evidence; in the real bathroom, the walls point the other way.",
    { x: x0, y: 2.15 + 2 * (sz + 0.5) - 0.1, w: 12.8 - x0, h: 0.6, fontSize: 11 });
}
s.addNotes("What is the model actually looking at? We ran two experiments. First, because the last step is a simple weighted sum, we can split each image's score exactly across the 3D points of its reconstructed scene. We labelled every point by surface type using only the geometry: floor, walls, tables and counters, ceiling, and object edges. On the left, across all 1,326 test images: it is not object edges, and fake rooms do not contain different things; real and fake rooms have the same mix of surfaces. What differs is the shape of big surfaces, especially floors and walls. Second, on the right, we deleted parts of the 3D scene and re-scored it: one small patch at a time in the middle column, one surface type at a time on the far right. Red means that part pushed toward generated, blue toward real. In this fake shower, removing the back wall removes the evidence. In this real bathroom, the walls are what make it look real. Removing walls swings the score more than anything else.");

// ---------- 7. generalization ----------
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
s.addText("It partly survives a generator it never saw (FLUX)", { placeholder: "title" });
img(s, "chart_flux.png", 0.5, 1.4, 7.6, 5.1, "FLUX chart");
img(s, "c0247_flux.jpg", 8.5, 1.55, 2.1, 2.1, "FLUX example");
s.addText([{ text: "FLUX.1 [schnell]", options: { bold: true, color: C.accent4, breakLine: true } }, { text: "same caption, a newer generator no part of our pipeline was trained on", options: { color: C.text2 } }],
  { isTextBox: true, x: 10.75, y: 1.6, w: 2.0, h: 2.0, fontSize: 13, valign: "top", margin: 0 });
bullets(s, [
  { text: "Our 3D readout drops from 0.89 to 0.77–0.80, but stays well above chance" },
  { text: "The hand-written rules stay at chance on FLUX (0.38–0.55)" },
  { text: "The signal remains informative when the generator changes" },
], { x: 8.5, y: 4.0, w: 4.3, h: 2.7, fontSize: 16 });
s.addNotes("But does this work on an unseen image generator? We tested our approach on Flux, which nothing in our pipeline had seen. Encouragingly, it still achieved about 0.77 to 0.80, while our hand-crafted rules stayed at chance. So the signal remains informative even when the image generator changes.");

// ---------- 8. takeaway ----------
pres.addSection({ title: "Takeaway" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Takeaway" });
s.addText("Takeaway: fake images carry a 3D tell", { placeholder: "title" });
{
  const hdr = (t, al) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.ink }, align: al || "center" } });
  const row = (m, a, b, kind) => {
    const fill = kind === "ours" ? "E6F2F1" : "FFFFFF";
    const col = kind === "ours" ? HEX.teal : HEX.ink;
    const o = { fill: { color: fill }, color: col, bold: kind === "ours" };
    return [{ text: m, options: Object.assign({}, o, { align: "left" }) }, { text: a, options: Object.assign({}, o, { align: "center" }) }, { text: b, options: Object.assign({}, o, { align: "center" }) }];
  };
  const grp = (t) => [{ text: t, options: { colspan: 3, bold: true, italic: true, color: HEX.slate, fill: { color: HEX.tint }, fontSize: 12 } }];
  s.addTable([
    [hdr("Method", "left"), hdr("Test AUROC"), hdr("FLUX AUROC")],
    grp("3D cues"),
    row("Hand-written geometric rules (5)", "0.45–0.59", "0.38–0.55"),
    row("Six depth statistics", "0.62", "0.51"),
    row("Ours: 3D reconstruction + pretrained 3D model", "0.88–0.89", "0.77–0.80", "ours"),
    grp("Published detectors (look at pixels, not 3D)"),
    row("AEROBLADE", "0.72", "0.91"),
    row("NPR", "0.98", "0.98"),
    row("CNNSpot (ImageNet)", "1.00", "0.96"),
    row("UnivFD (CLIP)", "1.00", "0.99"),
  ], { x: 0.6, y: 1.5, w: 6.9, colW: [4.1, 1.4, 1.4], fontSize: 14, fontFace: "Calibri", border: { type: "solid", pt: 0.5, color: HEX.line }, rowH: 0.42, valign: "middle", objectName: "Results table" });
  caption(s, "Pooled AUROC over SD 2.1, SDXL, SD 3, DALL·E 3, Midjourney; FLUX: 220 images, never used for training.", { x: 0.6, y: 6.35, w: 6.9, h: 0.3 });
}
bullets(s, [
  { text: [{ text: "What we found: ", options: { bold: true } }, { text: "a model pretrained on real-world 3D data, never shown a fake image, can help tell real images from AI-generated ones" }] },
  { text: "The evidence sits in the shape of floors and walls, and survives a generator it never saw", sub: true },
  { text: [{ text: "What this opens up: ", options: { bold: true } }, { text: "pixel-based detectors remain much stronger, but 3D geometry is a promising, potentially complementary direction for AI-image detection" }] },
  { text: [{ text: "Maybe we shouldn't just look more closely at the pixels. We should also look at the world behind them.", options: { italic: true, color: C.accent1 } }] },
], { x: 7.9, y: 1.5, w: 4.9, h: 5.2 });
s.addNotes("What we found: a model pretrained on real-world 3D data, which has never been shown a fake image, can help distinguish real images from AI-generated ones. The evidence sits in the shape of floors and walls, and it holds up on a generator it never saw. What this opens up: state-of-the-art pixel-based detectors remain much stronger, at 0.96 and above, so we are not offering a better detector. But 3D geometry offers a promising, potentially complementary direction for AI-image detection. Maybe we shouldn't just look more closely at the pixels. We should also look at the world behind them.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
