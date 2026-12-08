# Final presentation source

`CS180_280 Final Presentation.pptx` (and its PDF) are generated from these files.

- `charts.py`: result charts (`img/chart_*.png`); `diagrams.py`: the five rule sketches (`img/rule_*.png`); `probe_bars.py`: the per-example surface-removal bars (`img/probe_*_bars.png`). Run with Python + matplotlib from this folder.
- `build.js`: builds the deck with pptxgenjs (`NODE_PATH=<node_modules> node build.js out.pptx`). It loads `apply_theme.js` from the pptx skill by absolute path; edit that line if you rebuild elsewhere.
- `img/`: example images from the dataset (caption group c0247 and its FLUX image) and crops of the Colab probing figures (c0788_sd3_0, c0945_real_0).

Charts are images rather than native PowerPoint charts so they render the same in Keynote, PowerPoint and Google Slides.
