"""Run the open model SmolLM2-135M-Instruct (Hugging Face), one record per request, no API key.

  pip install llama-cpp-python llm-smollm2 --no-deps ; pip install numpy diskcache jinja2 typing-extensions
"""
import re, glob, sys, sysconfig
from pathlib import Path
from llama_cpp import Llama
L = Path(__file__).resolve().parent/"results"/"llm_outputs"
gg = glob.glob(sysconfig.get_paths()["purelib"] + "/llm_smollm2/*.gguf")[0]
m = Llama(gg, n_ctx=4096, verbose=False, seed=0)
for f in "ABC":
    if (L/f"run1/out_smollm2_{f}.txt").exists(): continue  # delete a file to run it again
    brief = (L/("brief_plain.txt" if f == "C" else "brief_strict.txt")).read_text().split("Output file format")[0]
    brief = brief.replace("For every record in the records file, write one explanation", "For the record below, write one explanation")
    out = ""
    for i, rec in re.findall(r"### (R\d+)\n(.*?)(?=\n### |\Z)", (L/f"records_{f}.txt").read_text(), re.S):
        r = m.create_chat_completion([{"role": "user", "content": brief + "\nRecord:\n" + rec.strip() + "\n\nWrite the explanation as one paragraph."}], temperature=0, max_tokens=450)
        out += f"### {i}\n" + " ".join(r["choices"][0]["message"]["content"].split()) + "\n\n"
    (L/"run1").mkdir(exist_ok=True); (L/f"run1/out_smollm2_{f}.txt").write_text(out); print(f, flush=True)
