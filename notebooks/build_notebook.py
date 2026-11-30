"""Generate notebooks/Kinyarwanda_POS_Tagger.ipynb from models.json (released model + accuracy).

python notebooks/build_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "mosesmmoisebidth/kinyarwanda-pos-tagger"
MANIFEST = json.load(open(os.path.join(ROOT, "models.json"), encoding="utf-8"))
M = MANIFEST["models"][0]
MID = M["id"]

SAMPLE = ("Inkubi y'umuyaga mwinshi bise cyclone Batsirai wagabanutse nyuma yo guhuha muri Madagasikari ugateza "
          "umwuzure. Ibiro by'iteganyagihe kuri iki kirwa byatangaje ko ku cyumweru inkubi y'umuyaga Batsirai "
          "yagabanutse ariko ko hateganijwe umwuzure kubera imvura nyinshi ivanze n'umuyaga yibasiye uburasirazuba "
          "bwa Madagasikari.")
RESULTS = open(os.path.join(ROOT, "notebooks", "results_table.md"), encoding="utf-8").read().strip()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md(f"""
# Kinyarwanda Part-of-Speech Tagger

Give it Kinyarwanda text and every word gets its part of speech (the 17
[Universal Dependencies](https://universaldependencies.org/u/pos/) tags: NOUN, VERB, PRON, ADP...).
The model is **{M['label']}** ({M['params']} parameters, pretrained on 76 African languages), fine-tuned on
[MasakhaPOS](https://github.com/masakhane-io/masakhane-pos) together with 19 other African languages, with
character and affix features and a CRF layer on top.

### How to use
1. Optional: **Runtime > Change runtime type > T4 GPU** (faster; CPU also works).
2. **Runtime > Run all**, or run the cells one by one with **Shift + Enter**.
3. Change the text in the form on the right of cell 2 and run it again.

### Results (MasakhaPOS Kinyarwanda test set: 604 sentences, about 17k words)
{RESULTS}

Code, training scripts and details: [github.com/{REPO}](https://github.com/{REPO})
"""),
    code(f"""
#@title 1. Setup: get the code and the trained model (about 2 minutes the first time)
import os, sys, subprocess, importlib
REPO_URL = "https://github.com/{REPO}"
REPO = "/content/kinyarwanda-pos-tagger"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "-q"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece"], check=True)
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "src"))
import kinpos_infer as K
importlib.reload(K)
MODEL_ID = {json.dumps(MID)}
K.get(MODEL_ID)
m = K.BY_ID[MODEL_ID]
acc = f"test accuracy {{m['test']:.2f}}%" if m.get("test") else f"dev accuracy {{m['dev']:.2f}}% (cell 4 measures test)"
print(f"Ready on {{'GPU' if K.DEVICE.type == 'cuda' else 'CPU'}}: {{m['label']}}, {{acc}}")
"""),
    code(f"""
#@title 2. Tag Kinyarwanda text
TEXT = {json.dumps(SAMPLE)} #@param {{type:"string"}}
result = K.tag(MODEL_ID, TEXT)
K.show(result, title=K.BY_ID[MODEL_ID]["label"])
print(K.as_text(result))
"""),
    code("""
#@title 3. Tag a whole text file (upload a .txt, get the tagged file back)
FORMAT = "conll" #@param ["conll", "inline"]
from google.colab import files
uploaded = files.upload()
for name in uploaded:
    out = os.path.splitext(name)[0] + ("_pos.conll" if FORMAT == "conll" else "_pos.txt")
    n = K.tag_file(MODEL_ID, name, out, FORMAT)
    print(f"{name}: {n} sentences tagged -> {out}")
    files.download(out)
"""),
    code("""
#@title 4. Check the accuracy yourself on the MasakhaPOS test set (about 1 minute on a T4)
K.evaluate_test(MODEL_ID);
"""),
    md(f"""
### Train the models yourself
Training scripts for every row of the results table (plain fine-tuning, the multilingual stage 1, the CRF baseline)
are in the repo; see **Reproduce** in the [README](https://github.com/{REPO}#reproduce).

### Credits
Data: MasakhaPOS (Dione et al., 2023), CC BY-NC 4.0, so the model is for non-commercial use. Pretrained models:
AfroXLMR (Alabi et al., 2022), XLM-RoBERTa (Meta AI), AfriBERTa (Ogueji et al., 2021), mBERT (Google).
"""),
]
nb = {"cells": cells, "metadata": {"colab": {"provenance": [], "name": "Kinyarwanda_POS_Tagger.ipynb"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}, "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(ROOT, "notebooks", "Kinyarwanda_POS_Tagger.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
