import pandas as pd
from wrds_conn import engine, RAW
with engine().connect() as c:
    ff = pd.read_sql("select * from ff.factors_monthly", c)
ff.to_parquet(f"{RAW}/ff_factors_monthly.parquet"); print(ff.columns.tolist(), ff.date.max())
