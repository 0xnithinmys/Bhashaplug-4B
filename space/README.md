---
title: BhashaPlug
colorFrom: yellow
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Website translator for 8 Indian languages, code-safe
---

# BhashaPlug

Translates website text into 8 Indian languages without breaking HTML, `{placeholders}`, `%s`, URLs or brand names.

- **Benchmark explorer:** real WebLoc-Bench outputs (1,600 held-out strings) from the base 4B model, BhashaPlug-4B and the 397B model, each with the checker's verdict.
- **Code-safety checker:** paste any translation (ChatGPT, Google Translate, anyone) and see which tags or placeholders it broke.
- **Translate:** live translation when a GPU backend is connected (`BACKEND_URL`).

Model: https://huggingface.co/Nithin9585/BhashaPlug-4B | Kaggle: https://www.kaggle.com/models/nithin958595/bhashaplug-4b | Code: https://github.com/0xnithinmys/Bhashaplug-4B
