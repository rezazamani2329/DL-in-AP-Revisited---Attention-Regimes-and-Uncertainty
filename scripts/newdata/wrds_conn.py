"""Connection to WRDS using the credentials in ~/.pgpass (no password is stored here)."""
import os

RAW = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new/raw"


def engine():
    import sqlalchemy as sa

    user = None
    with open(os.path.expanduser("~/.pgpass")) as f:
        for line in f:
            parts = line.strip().split(":")
            if parts[0].startswith("wrds-pgdata"):
                user = parts[3]
                break
    return sa.create_engine(
        f"postgresql://{user}@wrds-pgdata.wharton.upenn.edu:9737/wrds",
        connect_args={"sslmode": "require"},
    )
