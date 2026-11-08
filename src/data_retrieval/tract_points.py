from pathlib import Path
import pandas as pd

proc = Path(__file__).resolve().parents[2] / "data" / "processed" / "ACS"
d = pd.read_parquet(proc / "acs_tracts_all.parquet",
                    columns=["GEOID", "lat", "lon", "point_source", "exclude"])
d.to_csv(proc / "tract_points.csv", index=False)
print(len(d), d["point_source"].value_counts().to_dict())