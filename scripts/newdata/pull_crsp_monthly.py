"""Pull CRSP monthly stock file (CIZ format) 1960-2025 to a local parquet file."""
import pandas as pd
from wrds_conn import engine, RAW

q = """
select m.permno, m.permco, m.mthcaldt as date, m.mthret as ret, m.mthretx as retx,
       m.mthprc as prc, m.shrout, m.mthvol as vol, m.mthcap as mcap,
       m.primaryexch as exch, m.sharetype, m.securitytype, m.securitysubtype,
       m.usincflg, m.issuertype, m.tradingstatusflg as tstat, m.siccd,
       m.mthdelflg as delflg, m.mthcumfacpr as cfacpr
from crsp.msf_v2 m
where m.mthcaldt between '1960-01-01' and '2025-12-31'
"""
with engine().connect() as c:
    df = pd.read_sql(q, c)
df.to_parquet(f"{RAW}/crsp_msf_v2.parquet")
print(df.shape, df.date.min(), df.date.max())
