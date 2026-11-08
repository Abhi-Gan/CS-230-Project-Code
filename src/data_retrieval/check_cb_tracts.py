from pathlib import Path
import geopandas as gpd, pandas as pd

here = Path(__file__).resolve().parents[2]  # src/data_retrieval -> src -> repo root
cb = gpd.read_file(here / "data/raw/ref/cb_2024_us_tract_500k.zip")
acs = pd.read_parquet(here / "data/processed/ACS/acs_tracts_all.parquet", columns=["GEOID"])
cb = cb[cb["GEOID"].str[:2].isin(acs["GEOID"].str[:2].unique())]
missing = sorted(set(acs["GEOID"]) - set(cb["GEOID"]))
print(len(cb), "polygons in our states;", len(missing), "ACS tracts with no polygon:", missing[:10])

a = pd.read_parquet(here / "data/processed/ACS/acs_tracts_all.parquet",
                    columns=["GEOID", "exclude", "flag_water_code", "flag_zero_land"])
m = a[a["GEOID"].isin(missing)]
print(m[["exclude", "flag_water_code", "flag_zero_land"]].value_counts())
print("Missing polygons but NOT excluded:", m.loc[~m["exclude"], "GEOID"].tolist())