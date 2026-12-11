"""Pull CRSP daily stock data year by year (legacy file to 2024, CIZ v2 file for 2025)."""
import os, sys
import pandas as pd
from wrds_conn import engine, RAW

out = f"{RAW}/crsp_daily"; os.makedirs(out, exist_ok=True)
start, end = int(sys.argv[1]), int(sys.argv[2])
with engine().connect() as c:
    for y in range(start, end + 1):
        f = f"{out}/dsf_{y}.parquet"
        if os.path.exists(f):
            continue
        if y <= 2024:
            q = f"""select permno, date, ret, prc, vol, shrout, bidlo, askhi, bid, ask
                    from crsp.dsf where date between '{y}-01-01' and '{y}-12-31'"""
        else:
            q = f"""select permno, dlycaldt as date, dlyret as ret, dlyprc as prc, dlyvol as vol,
                    shrout, dlylow as bidlo, dlyhigh as askhi, dlybid as bid, dlyask as ask
                    from crsp.dsf_v2 where dlycaldt between '{y}-01-01' and '{y}-12-31'"""
        df = pd.read_sql(q, c)
        df.to_parquet(f)
        print(y, df.shape, flush=True)
