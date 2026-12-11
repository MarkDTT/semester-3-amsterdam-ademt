import os, re, json, time
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor

INPUT = "H3_texts.csv"
DONE = "llm_400.csv"        
OUTPUT = "llm_all.csv"
THEMES = ["flavour", "lifestyle", "health"]

client = OpenAI(api_key=os.environ["UVA_LLM_KEY"], base_url="https://llmproxy.uva.nl/v1", timeout=300)   # max 5 min per text
CODEBOOK = open("codebook.txt").read()


def ask_llm(text):
    for attempt in range(3):                     
        try:
            response = client.chat.completions.create(
                model="Qwen3.5", temperature=0, max_tokens=6000,      
                messages=[{"role": "system", "content": CODEBOOK},
                          {"role": "user", "content": text}])
            answer = response.choices[0].message.content or ""
            return json.loads(re.findall(r"\{.*?\}", answer)[-1])
        except Exception:
            time.sleep(15)
    return {}


clean = lambda s: s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

# start from the saved file if it exists, otherwise from the texts
if os.path.exists(OUTPUT):
    df = pd.read_csv(OUTPUT)
else:
    df = pd.read_csv(INPUT, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    done = pd.read_csv(DONE)
    done = done.assign(key=clean(done["text"])).drop_duplicates("key").set_index("key")
    for t in THEMES:
        df["llm_" + t] = clean(df["text"]).map(done["llm_" + t])   # copy labels of the 400

todo = df.index[df["llm_health"].isna()].tolist()
print(f"{len(todo)} of {len(df)} texts still to label")

# 25 texts at a time, saved after each batch
for start in range(0, len(todo), 25):
    batch = todo[start:start + 25]
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(ask_llm, df.loc[batch, "text"].astype(str)))
    for i, r in zip(batch, results):
        for t in THEMES:
            df.at[i, "llm_" + t] = r.get(t)
    df.to_csv(OUTPUT, index=False)
    print(f"{time.strftime('%H:%M')} saved: {start + len(batch)} of {len(todo)} done", flush=True)

print("still missing:", df["llm_health"].isna().sum(), "(run again to retry those)")