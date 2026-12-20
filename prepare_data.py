"""extract official archives supplied by user to the project root."""
from pathlib import Path
from zipfile import ZipFile
import argparse,shutil
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('gdf_zip',type=Path); p.add_argument('labels_zip',type=Path); a=p.parse_args()
    for path,suffix in [(a.gdf_zip,'gdf'),(a.labels_zip,'mat')]:
        with ZipFile(path) as z:
            names={Path(n).name:n for n in z.namelist()}
            for i in range(1,10):
                for session in 'TE':
                    name=f'A{i:02d}{session}.{suffix}'
                    if name not in names: raise FileNotFoundError(f'{name} missing from {path}')
                    with z.open(names[name]) as src,(ROOT/name).open('wb') as dst: shutil.copyfileobj(src,dst)
    print('All 36 files extracted to',ROOT)
