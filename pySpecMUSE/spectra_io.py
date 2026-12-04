# SPDX-License-Identifier: LGPL-3.0-or-later
#
# This file is part of pySpecMUSE.
# Copyright (C) 2023-2026 the pySpecMUSE authors (see README)
#
# pySpecMUSE is free software: you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option) any
# later version.
#
# pySpecMUSE is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with pySpecMUSE (files COPYING.LESSER and COPYING). If not, see
# <https://www.gnu.org/licenses/>.
"""Write one-dimensional spectra to FITS files.

CubeMUSE.write_spectra_fits is the thin wrapper that writes all the stars of a pointing.
"""

import numpy as np
from astropy.io import fits

FLUX_BUNIT = 'erg/(s cm2 Angstrom)'


def spectral_wcs_cards(wl, wave_unit='Angstrom', ctype='AWAV', rtol=1e-6):
    """Linear spectral WCS keywords for a wavelength grid.

    MUSE wavelengths are in air, hence the default CTYPE1 = 'AWAV'.

    :param wl: (array) wavelengths, uniformly spaced
    :return: list of (keyword, value, comment)
    :raises ValueError: if the grid is not linear
    """
    wl = np.asarray(wl, dtype=float)
    if len(wl) < 2:
        raise ValueError("at least two wavelengths are needed for a spectral WCS")
    step = (wl[-1] - wl[0]) / (len(wl) - 1)
    if not np.allclose(np.diff(wl), step, rtol=rtol, atol=0):
        raise ValueError("the wavelength grid is not linear")
    return [('CTYPE1', ctype, 'air wavelength' if ctype == 'AWAV' else ''),
            ('CUNIT1', wave_unit, 'wavelength unit'),
            ('CRPIX1', 1.0, 'reference pixel'),
            ('CRVAL1', float(wl[0]), 'wavelength at the reference pixel'),
            ('CDELT1', float(step), 'wavelength step')]


def write_star_fits(filename, wl, extensions, header_cards=None, wave_unit='Angstrom',
                    overwrite=True):
    """Write the spectra of one star to a multi-extension FITS file.

    The primary HDU has no data and holds header_cards; each extension is a 1-d image
    with the linear spectral WCS of wl.

    :param filename: (string) output file
    :param wl: (array) wavelength grid, uniformly spaced
    :param extensions: list of (EXTNAME, data, BUNIT, comment); data with the length of wl
    :param header_cards: list of (keyword, value, comment) for the primary header
    :param wave_unit: (string) unit of wl
    :param overwrite: (bool) overwrite an existing file
    """
    wcs_cards = spectral_wcs_cards(wl, wave_unit=wave_unit)
    prim = fits.PrimaryHDU()
    for key, value, comment in (header_cards or []):
        prim.header[key] = (value, comment)
    hdus = [prim]
    for extname, data, bunit, comment in extensions:
        data = np.asarray(data, dtype=np.float64)
        if data.shape != np.shape(wl):
            raise ValueError("extension {0}: shape {1} differs from the wavelength grid {2}".format(
                extname, data.shape, np.shape(wl)))
        hdu = fits.ImageHDU(data, name=extname)
        for key, value, kcomment in wcs_cards:
            hdu.header[key] = (value, kcomment)
        if bunit is not None:
            hdu.header['BUNIT'] = (bunit, 'data unit')
        if comment:
            hdu.header['COMMENT'] = comment
        hdus.append(hdu)
    fits.HDUList(hdus).writeto(filename, overwrite=overwrite)
