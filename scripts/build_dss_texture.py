"""Convert the bundled CDS DSS2 Color HiPS overview to a J2000 texture.

Only the packager needs astropy-healpix. Runtime uses a 2:1 JPEG with RA
increasing to the right from 0 deg and Dec decreasing from the top pole.
"""

import argparse
from pathlib import Path

from astropy import units as u
from astropy_healpix import HEALPix
import numpy as np
from PIL import Image


def build(source: Path, destination: Path) -> None:
    with Image.open(source) as image:
        if image.size != (1728, 1856):
            raise ValueError(f'Unexpected Norder3 Allsky size {image.size}: {source}')
        mosaic = np.asarray(image.convert('RGB'))
    width, height = 4096, 2048
    texture = np.empty((height, width, 3), dtype=np.uint8)
    healpix = HEALPix(nside=512, order='nested')
    ra = ((np.arange(width) + .5) * 360 / width)[None, :] * u.deg
    for row in range(0, height, 64):
        dec = (90 - (np.arange(row, row + 64) + .5) * 180 / height)[:, None] * u.deg
        pixel = healpix.lonlat_to_healpix(ra, dec)
        tile, local = pixel // 4096, pixel % 4096
        x = sum(((local >> (2 * b)) & 1) << b for b in range(6))
        y = sum(((local >> (2 * b + 1)) & 1) << b for b in range(6))
        # The HiPS JPEG row is the nested x coordinate, its column is y.
        texture[row:row + 64] = mosaic[(tile // 27) * 64 + x, (tile % 27) * 64 + y]
    Image.fromarray(texture).save(destination, quality=95, subsampling=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('allsky', type=Path)
    parser.add_argument('texture', type=Path)
    args = parser.parse_args()
    build(args.allsky, args.texture)
