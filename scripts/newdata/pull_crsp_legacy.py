"""Pull the legacy CRSP monthly stock file (SIZ format, ends 2024) with names and delistings.
CPZ's returns match this file exactly, so it is used to recover their stock universe."""
import pandas as pd
from wrds_conn import engine, RAW

with engine().connect() as c:
    msf = pd.read_sql("""select permno, permco, date, ret, retx, prc, shrout, vol, cfacpr, cfacshr
                         from crsp.msf where date >= '1960-01-01'""", c)
    names = pd.read_sql("select permno, namedt, nameendt, shrcd, exchcd, siccd from crsp.msenames", c)
    dl = pd.read_sql("select permno, dlstdt, dlret, dlstcd from crsp.msedelist", c)
msf.to_parquet(f"{RAW}/crsp_msf_legacy.parquet")
names.to_parquet(f"{RAW}/crsp_msenames.parquet")
dl.to_parquet(f"{RAW}/crsp_msedelist.parquet")
print(msf.shape, msf.date.min(), msf.date.max(), names.shape, dl.shape)
