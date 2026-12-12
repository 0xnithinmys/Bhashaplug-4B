"""Step 1a: download the human translations (.po files) from translate.wordpress.org (GPL).

3 projects x 8 languages = 24 files in data/raw/wp/: WordPress admin, WordPress core, WooCommerce.
Run:  python -m pipeline.data.download_po
Note: these are live exports, so a fresh download can differ slightly from the snapshot behind
data/pairs/train.jsonl and data/pairs/test.jsonl (the canonical files, included in this repo).
"""
import os
import urllib.request

LANGS = ["hi", "mr", "bn", "gu", "ta", "te", "kn", "ml"]
PROJECTS = {
    "admin": "https://translate.wordpress.org/projects/wp/dev/admin/{lang}/default/export-translations/?format=po",
    "core": "https://translate.wordpress.org/projects/wp/dev/{lang}/default/export-translations/?format=po",
    "woo": "https://translate.wordpress.org/projects/wp-plugins/woocommerce/stable/{lang}/default/export-translations/?format=po",
}
OUT = "data/raw/wp"

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, url in PROJECTS.items():
        for lang in LANGS:
            path = f"{OUT}/{name}-{lang}.po"
            if not os.path.exists(path):
                urllib.request.urlretrieve(url.format(lang=lang), path)
            print(path, os.path.getsize(path))
