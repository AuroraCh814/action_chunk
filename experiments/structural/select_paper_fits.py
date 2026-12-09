"""Select both positive-beta endpoints at the largest training budget."""
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parent
    with np.load(root / "fits.npz") as fits:
        indices = np.isin(fits["plant_index"], [1, 3]) & (fits["N"] == 65_536)
        selected = {key: fits[key][indices] for key in fits.files}
    for plant in [1, 3]:
        replicates = selected["replicate_index"][selected["plant_index"] == plant]
        np.testing.assert_array_equal(replicates, np.arange(200))
    np.savez_compressed(root / "selected_fits.npz", **selected)

    # BLAS implementations may give slightly different least-squares solutions.
    with np.load(root.parent / "inputs" / "selected_fits.npz") as reference:
        if set(selected) != set(reference.files):
            raise ValueError("The fitted array fields differ from the paper inputs.")
        for key, values in selected.items():
            np.testing.assert_allclose(values, reference[key], rtol=1e-8, atol=1e-8, err_msg=key)
    print("All fitted arrays agree with the archived inputs for 400 paper fits.")


if __name__ == "__main__":
    main()
