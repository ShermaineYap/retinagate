"""One-off: convert id arrays in feature files written before the dtype fix (own files only)."""
import sys
import numpy as np
for p in sys.argv[1:]:
    f = np.load(p, allow_pickle=True)
    if f["image_id"].dtype == object:
        np.savez_compressed(p, X=f["X"], image_id=f["image_id"].astype(str), dataset=f["dataset"].astype(str))
        print("fixed", p)
