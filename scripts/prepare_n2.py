"""Join raw snapshots without price interpolation or backward filling."""
from pathlib import Path
import numpy as np
import pandas as pd

base = Path('data/raw')
def read(name):
    frame = pd.read_csv(base / (name + '.csv'), index_col=0, parse_dates=True)
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    return frame

tail = read('n2_extension')
for suffix in ('', '_index'):
    old = read('india_top20' + suffix)
    if suffix:
        old = pd.concat([read('n2_first_index'), old], verify_integrity=True)
    extension = tail[old.columns]
    assert extension.index[0] == old.index[-1]
    np.testing.assert_allclose(old.iloc[-1], extension.iloc[0], rtol=1e-8)
    combined = pd.concat([old, extension.iloc[1:]], verify_integrity=True)
    assert (combined > 0).all().all()
    combined.to_csv(base / ('n2_panel' + suffix + '.csv'))
