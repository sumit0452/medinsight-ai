"""Optional command-line preparation, same real data as the dashboard."""
import sys
from model import load_raw,clean_frame
from config import MODULES
if __name__=='__main__':
    keys=sys.argv[1:] or list(MODULES); failed=False
    for k in keys:
        try:
            x,y,n=clean_frame(k,load_raw(k));print(f'{k}: {n} source rows, {len(x)} usable')
        except Exception as e: print(f'{k}: {e}');failed=True
    sys.exit(int(failed))
