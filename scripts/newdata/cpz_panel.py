"""Long-format panel of CPZ's released characteristics with recovered PERMNOs (for validation)."""
import numpy as np, pandas as pd
from wrds_conn import RAW

CPZ = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets/char"
mp = pd.read_parquet(f"{RAW}/cpz_permno_map.parquet")
frames = []
for split in ["train", "valid", "test"]:
    z = np.load(f"{CPZ}/Char_{split}.npz")
    d, var = z["data"], [str(v) for v in z["variable"]]
    s = mp[mp.split == split]
    vals = d[s.t.values, s.col.values, :]
    f = pd.DataFrame(vals, columns=var)
    f.insert(0, "permno", s.permno.values); f.insert(0, "date", s.date.values)
    frames.append(f)
p = pd.concat(frames, ignore_index=True).dropna(subset=["permno"])
p["permno"] = p.permno.astype(int)
p = p.drop_duplicates(["date", "permno"], keep=False)
p.to_parquet(f"{RAW}/cpz_panel.parquet")
print(p.shape, p.date.min(), p.date.max())
# are r2_1 and ST_REV the same in CPZ?
print("corr(r2_1, ST_REV) =", round(p[["r2_1", "ST_REV"]].corr().iloc[0, 1], 4))
