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
"""Flux calibration of extracted spectra against broad-band photometry.

The spectra are integrated through the filter curves of an external photometric
catalogue (e.g. WFI V, R, I), converted to Vega magnitudes, and compared with the
catalogue magnitudes of the matched stars. By default the Vega zero point of each
band is computed from its filter curve and the CALSPEC spectrum of Vega (Vega = 0
mag in all bands); the Gaia bands use the Vega zero points of the Gaia archive. The robust median offset in each band,
placed at the pivot wavelength of the filter, is fitted with a low-order polynomial
in wavelength, dmag(lambda). The multiplicative correction for the spectra is

    factor(lambda) = 10**(0.4 * dmag(lambda)),   dmag = m_synthetic - m_catalogue

so that a spectrum that is too faint (dmag > 0) is scaled up.

The functions work on plain arrays; CubeMUSE.compute_flux_correction is the thin
wrapper that runs them on the spectra of a pointing.
"""

import os
import warnings

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

# Vega zero points of the MUSE pipeline (FITS headers of the reconstructed images)
# for flux densities in erg s^-1 cm^-2 Angstrom^-1, in the convention
#     m = -2.5 * log10(F) - zp
MUSE_VEGA_ZP = {'B': 20.522241, 'V': 21.103851, 'R': 21.671008, 'I': 22.392122}

# speed of light [Angstrom s^-1]
C_ANGSTROM = 2.99792458e18

# Gaia (E)DR3 passbands and zero points (Riello et al. 2021, A&A 649, A3), bundled
# from https://www.cosmos.esa.int/web/gaia/edr3-passbands; they apply to DR3 too
GAIA_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'gaia_edr3')
GAIA_MAG_COLUMNS = {'G': 'phot_g_mean_mag', 'BP': 'phot_bp_mean_mag', 'RP': 'phot_rp_mean_mag'}
# Gaia gives no magnitude errors: they follow from the flux signal-to-noise ratio
GAIA_ERR_COLUMNS = {'G': 'phot_g_mean_flux_over_error', 'BP': 'phot_bp_mean_flux_over_error',
                    'RP': 'phot_rp_mean_flux_over_error'}
# 2.5 / ln(10): sigma_m = MAG_PER_FLUX * sigma_F / F
MAG_PER_FLUX = 2.5 / np.log(10.)

# ESO/MPG 2.2m WFI V/89 (ESO#843), Rc/162 (ESO#844) and I/203 (ESO#879) curves, bundled
# from the SVO Filter Profile Service: 'full' response (filter x optics x CCD) and
# 'filter' only. Default columns: those of the WFI catalogue of Trumpler 14
# (Trumpler14.VEGA: RA, Dec, v, ev, r, er, i, ei; 99.9999 = no measurement)
WFI_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'wfi')
WFI_FILTER_FILES = {'V': 'WFI_V_ESO843', 'R': 'WFI_Rc_ESO844', 'I': 'WFI_I_ESO879'}
WFI_MAG_COLUMNS = {'V': 'v', 'R': 'r', 'I': 'i'}
WFI_ERR_COLUMNS = {'V': 'ev', 'R': 'er', 'I': 'ei'}

# Vega spectrum (HST CALSPEC alpha_lyr_stis_012, Bohlin et al. 2020), used to compute
# the Vega zero point of any filter. Default system of all bands: Vega magnitudes,
# with Vega = VEGA_MAG in every band (the VEGAMAG convention of synphot; it
# reproduces MUSE_VEGA_ZP with the Bessell curves to 0.01-0.03 mag)
VEGA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'vega',
                         'alpha_lyr_stis_012.fits')
VEGA_MAG = 0.0
_VEGA_CACHE = {}

_trapz = getattr(np, 'trapezoid', None) or np.trapz


def read_filter_curve(filename, wl_col=None, thr_col=None, wl_scale=1.0, thr_scale=1.0,
                      format=None):
    """Read a filter transmission curve from an ASCII or FITS table.

    :param filename: (string) table file
    :param wl_col: (string) wavelength column (default: first column)
    :param thr_col: (string) throughput column (default: second column)
    :param wl_scale: (float) factor to convert the wavelengths to Angstrom
        (e.g. 10 for nm)
    :param thr_scale: (float) factor to convert the throughput to a fraction
        (e.g. 0.01 for percent)
    :param format: (string) astropy Table format (default: 'fits' for .fits/.fit
        files, 'ascii' otherwise)
    :return: (wl, throughput) arrays, sorted by wavelength
    """
    if format is None:
        format = 'fits' if str(filename).lower().endswith(('.fits', '.fit', '.fits.gz')) else 'ascii'
    tab = Table.read(filename, format=format)
    wl = np.asarray(tab[wl_col if wl_col else tab.colnames[0]], dtype=float) * wl_scale
    thr = np.asarray(tab[thr_col if thr_col else tab.colnames[1]], dtype=float) * thr_scale
    ok = np.isfinite(wl) & np.isfinite(thr)
    order = np.argsort(wl[ok])
    return wl[ok][order], thr[ok][order]


def ab_zero_point(filt):
    """Zero point that turns the photon-weighted mean flux density into an AB magnitude.

    For the photon-weighted mean F = int f_lambda T lambda / int T lambda, the
    photon-weighted mean f_nu is F * lambda_p**2 / c (lambda_p = pivot wavelength), so

        m_AB = -2.5 log10(F) - zp,   zp = 48.60 + 2.5 log10(lambda_p**2 / c)

    with F in erg s^-1 cm^-2 Angstrom^-1. Only the shape of the filter curve matters.
    """
    lp = pivot_wavelength(filt)
    return 48.60 + 2.5 * np.log10(lp ** 2 / C_ANGSTROM)


def read_vega_spectrum(filename=None):
    """Spectrum of Vega used for the Vega zero points.

    :param filename: (string) FITS table with columns WAVELENGTH [Angstrom] and FLUX
        [erg s^-1 cm^-2 Angstrom^-1] (default: the CALSPEC alpha_lyr_stis_012 spectrum
        bundled with pySpecMUSE)
    :return: (wl, flux) arrays, sorted by wavelength
    """
    filename = filename or VEGA_FILE
    if filename not in _VEGA_CACHE:
        from astropy.io import fits
        with fits.open(filename) as h:
            d = h[1].data
            wl = np.asarray(d['WAVELENGTH'], dtype=float)
            flux = np.asarray(d['FLUX'], dtype=float)
        ok = np.isfinite(wl) & np.isfinite(flux)
        order = np.argsort(wl[ok])
        _VEGA_CACHE[filename] = (wl[ok][order], flux[ok][order])
    return _VEGA_CACHE[filename]


def vega_zero_point(filt, weighting='photon', vega_mag=None, vega_file=None):
    """Zero point that turns the mean flux density through a filter into a Vega magnitude.

    The spectrum of Vega is integrated through the filter with the same weighting as
    the spectra (synthetic_flux), and the zero point is set so that Vega has magnitude
    vega_mag:

        m_Vega = -2.5 log10(F) - zp,   zp = -2.5 log10(F_Vega) - vega_mag

    with F in erg s^-1 cm^-2 Angstrom^-1.

    :param filt: (wl [Angstrom], throughput) filter curve
    :param weighting: 'photon' or 'energy', see synthetic_flux
    :param vega_mag: (float) magnitude of Vega in this band (default VEGA_MAG = 0)
    :param vega_file: (string) Vega spectrum, see read_vega_spectrum
    :return: zero point
    """
    vwl, vflux = read_vega_spectrum(vega_file)
    fwl, fthr = np.asarray(filt[0], dtype=float), np.asarray(filt[1], dtype=float)
    nonzero = fwl[fthr > 0]
    if nonzero.min() < vwl.min() or nonzero.max() > vwl.max():
        raise ValueError("the filter ({0:.0f}-{1:.0f} A) extends beyond the Vega spectrum "
                         "({2:.0f}-{3:.0f} A)".format(nonzero.min(), nonzero.max(), vwl.min(), vwl.max()))
    # Vega spectrum on its own grid, plus the filter grid where the filter is finer
    sel = (vwl >= fwl.min()) & (vwl <= fwl.max())
    grid = np.union1d(vwl[sel], fwl)
    fv = np.interp(grid, vwl, vflux)
    flux = synthetic_flux(grid, fv, (fwl, fthr), weighting=weighting)
    return float(-2.5 * np.log10(flux) - (VEGA_MAG if vega_mag is None else vega_mag))


def make_band(name, filt, column, zp=None, system=None, mag_offset=0.0, err_column=None,
              err_kind='mag', vega_mag=None, **filter_kwargs):
    """Define a photometric band for compute_flux_correction.

    The band can be any filter: give its transmission curve, and the synthetic
    magnitudes are Vega magnitudes, with the zero point computed from the filter
    curve and the spectrum of Vega (see vega_zero_point). An explicit zero point or
    the AB system can be given instead.

    :param name: (string) band name, used in the output tables and FITS headers
    :param filt: (wl [Angstrom], throughput) arrays, or the name of a filter file
        read with read_filter_curve (filter_kwargs: wl_col, thr_col, wl_scale,
        thr_scale, format)
    :param column: (string) magnitude column of the photometric catalogue
    :param zp: (float) explicit zero point for m = -2.5 log10(F) - zp, with F the mean
        flux density in erg s^-1 cm^-2 Angstrom^-1 (as MUSE_VEGA_ZP); it must belong to
        this filter curve. Default None: computed from the filter curve
    :param system: photometric system of the catalogue magnitudes, used when zp is
        not given: 'Vega' (default; see vega_zero_point) or 'AB' (see ab_zero_point)
    :param mag_offset: (float) added to the magnitude: m = -2.5 log10(F) - zp + mag_offset,
        e.g. for a catalogue with a known offset from the standard system
    :param vega_mag: (float) magnitude of Vega in this band for system='Vega'
        (default VEGA_MAG = 0)
    :param err_column: (string) column of the catalogue with the uncertainty of the
        magnitudes; None if the catalogue has none (the errors of the points then come
        from the spectra only)
    :param err_kind: 'mag' if err_column holds magnitude errors, 'snr' if it holds the
        flux signal-to-noise ratio F / sigma_F (as Gaia's phot_*_mean_flux_over_error),
        converted to sigma_m = 2.5 / ln(10) / snr
    :return: band dictionary
    """
    band = {'name': name, 'filter': filt, 'column': column, 'mag_offset': mag_offset,
            'err_column': err_column, 'err_kind': err_kind}
    if zp is not None:
        band['zp'] = zp
    if system is not None:
        band['system'] = system
    if vega_mag is not None:
        band['vega_mag'] = vega_mag
    band.update(filter_kwargs)
    return band


_FILTER_KEYS = ('wl_col', 'thr_col', 'wl_scale', 'thr_scale', 'format')


def resolve_band(band, weighting='photon'):
    """Check a band dictionary, read its filter and compute its effective zero point.

    :param band: dictionary with 'name', 'filter', 'column'; optional 'zp' or 'system'
        ('Vega', the default, or 'AB'), 'vega_mag', 'mag_offset', 'err_column',
        'err_kind' and, for a filter file, the keywords of read_filter_curve (see
        make_band)
    :param weighting: synthetic photometry weighting; the AB system requires 'photon'
    :return: dictionary with 'name', 'filter' ((wl, throughput) arrays), 'column',
        'zp' (effective: m = -2.5 log10(F) - zp), 'system' (magnitude system: 'Vega',
        'AB', or 'zp' for an explicit zero point), 'err_column' and 'err_kind'
    """
    for key in ('name', 'filter', 'column'):
        if key not in band:
            raise ValueError("band {0!r}: missing {1!r}".format(band.get('name', band), key))
    name = str(band['name'])
    filt = band['filter']
    if isinstance(filt, str):
        filt = read_filter_curve(filt, **{k: band[k] for k in _FILTER_KEYS if k in band})
    fwl, fthr = np.asarray(filt[0], dtype=float), np.asarray(filt[1], dtype=float)
    if fwl.shape != fthr.shape or fwl.ndim != 1 or len(fwl) < 2:
        raise ValueError("band {0}: the filter must be two 1-d arrays of equal length".format(name))
    order = np.argsort(fwl)
    fwl, fthr = fwl[order], fthr[order]
    if np.any(fthr < 0) or not np.any(fthr > 0):
        raise ValueError("band {0}: the throughput must be non-negative and not all zero".format(name))
    if fwl.max() < 1000.:
        warnings.warn("band {0}: filter wavelengths end at {1:.1f}: are they in Angstrom? "
                      "(use wl_scale=10 for nm)".format(name, fwl.max()))
    filt = (fwl, fthr)

    has_zp = band.get('zp') is not None
    system = band.get('system')
    if has_zp and system is not None:
        raise ValueError("band {0}: give either 'zp' or 'system', not both".format(name))
    if has_zp:
        zp, system = float(band['zp']), 'zp'
    elif system is None or str(system).upper() in ('VEGA', 'VEGAMAG'):
        zp, system = vega_zero_point(filt, weighting=weighting, vega_mag=band.get('vega_mag')), 'Vega'
    elif str(system).upper() == 'AB':
        if weighting != 'photon':
            raise ValueError("band {0}: the AB system requires weighting='photon'".format(name))
        zp, system = ab_zero_point(filt), 'AB'
    else:
        raise ValueError("band {0}: system must be 'Vega' or 'AB', not {1!r}".format(name, system))
    zp -= float(band.get('mag_offset', 0.0))
    # final magnitude system, when mag_offset converts to another one (gaia_bands)
    system = band.get('system_label') or system
    err_kind = band.get('err_kind') or 'mag'
    if err_kind not in ('mag', 'snr'):
        raise ValueError("band {0}: err_kind must be 'mag' or 'snr', not {1!r}".format(name, err_kind))
    return {'name': name, 'filter': filt, 'column': band['column'], 'zp': zp, 'system': system,
            'err_column': band.get('err_column'), 'err_kind': err_kind}


def read_gaia_passbands(filename=None):
    """Gaia (E)DR3 G, BP and RP passbands (Riello et al. 2021).

    :param filename: (string) passband.dat in the ESA/CDS format (default: the copy
        bundled with pySpecMUSE)
    :return: dictionary {'G': (wl, S), 'BP': (wl, S), 'RP': (wl, S)}, wl in Angstrom
        and S the total response (zero where the passband is not defined)
    """
    d = np.loadtxt(filename or os.path.join(GAIA_DATA_DIR, 'passband.dat'))
    wl = d[:, 0] * 10.
    out = {}
    for name, col in (('G', 1), ('BP', 3), ('RP', 5)):
        s = d[:, col].copy()
        s[s >= 99.] = 0.          # 99.99 = not defined
        out[name] = (wl, s)
    return out


def read_gaia_zero_points(filename=None):
    """Gaia (E)DR3 zero points (Riello et al. 2021), for magnitudes from count rates.

    :param filename: (string) zeropt.dat in the ESA/CDS format (default: bundled copy)
    :return: dictionary {'VEGAMAG': {'G': (zp, err), 'BP': ..., 'RP': ...}, 'AB': {...}}
    """
    out = {}
    with open(filename or os.path.join(GAIA_DATA_DIR, 'zeropt.dat')) as f:
        for line in f:
            p = line.split()
            if len(p) != 7:
                continue
            v = [float(x) for x in p[:6]]
            out[p[6].upper()] = {'G': (v[0], v[1]), 'BP': (v[2], v[3]), 'RP': (v[4], v[5])}
    return out


def gaia_bands(bands=('G', 'BP', 'RP'), system='VEGAMAG', passband_file=None,
               zeropoint_file=None, columns=None, err_columns=None):
    """Band definitions for calibrating against Gaia (E)DR3 photometry.

    Synthetic magnitudes are computed in the AB system from the Gaia passbands and,
    for system='VEGAMAG' (the default: the Vega system of the magnitudes in the Gaia
    archive), shifted by ZP_VEGAMAG - ZP_AB from the Gaia zero-point table. This keeps
    the Gaia definition of the Vega system (Riello et al. 2021) rather than the generic
    one of vega_zero_point; the bands table reports system 'Vega (Gaia)'.

    Note that MUSE (4750-9350 A) covers only part of the Gaia passbands (about 87% of
    the photon-weighted G response, 72% of BP and 92% of RP): the missing part of the
    spectrum makes the synthetic magnitudes depend on the stellar colour.

    :param bands: Gaia bands to use, among 'G', 'BP', 'RP'
    :param system: 'VEGAMAG' or 'AB'
    :param passband_file: Gaia passband file (default: bundled copy)
    :param zeropoint_file: Gaia zero-point file (default: bundled copy)
    :param columns: dictionary band -> catalogue column (default: phot_g_mean_mag,
        phot_bp_mean_mag, phot_rp_mean_mag)
    :param err_columns: dictionary band -> catalogue column with the flux
        signal-to-noise ratio, from which the magnitude errors are computed (default:
        phot_g_mean_flux_over_error, phot_bp_mean_flux_over_error,
        phot_rp_mean_flux_over_error)
    :return: list of band dictionaries
    """
    system = str(system).upper()
    if system not in ('VEGAMAG', 'AB'):
        raise ValueError("system must be 'VEGAMAG' or 'AB', not {0!r}".format(system))
    pb = read_gaia_passbands(passband_file)
    zps = read_gaia_zero_points(zeropoint_file)
    cols = dict(GAIA_MAG_COLUMNS)
    if columns:
        cols.update(columns)
    ecols = dict(GAIA_ERR_COLUMNS)
    if err_columns:
        ecols.update(err_columns)
    out = []
    for b in bands:
        if b not in pb:
            raise ValueError("unknown Gaia band {0!r} (use 'G', 'BP', 'RP')".format(b))
        offset = 0. if system == 'AB' else zps['VEGAMAG'][b][0] - zps['AB'][b][0]
        band = make_band(b, pb[b], cols[b], system='AB', mag_offset=offset,
                         err_column=ecols.get(b), err_kind='snr')
        band['system_label'] = 'AB' if system == 'AB' else 'Vega (Gaia)'
        out.append(band)
    return out


def read_wfi_passbands(response='full'):
    """ESO/MPG 2.2m WFI V/89 (ESO#843), Rc/162 (ESO#844) and I/203 (ESO#879) passbands.

    The curves are bundled with pySpecMUSE, from the SVO Filter Profile Service.

    :param response: 'full' (filter x telescope and instrument optics x CCD quantum
        efficiency, the response to use for synthetic photometry) or 'filter' (the
        filter transmission alone, as in the ESO filter files)
    :return: dictionary {'V': (wl, T), 'R': (wl, T), 'I': (wl, T)}, wl in Angstrom
    """
    if response not in ('full', 'filter'):
        raise ValueError("response must be 'full' or 'filter', not {0!r}".format(response))
    sfx = '_filter' if response == 'filter' else ''
    return {b: read_filter_curve(os.path.join(WFI_DATA_DIR, f + sfx + '.dat'), format='ascii.no_header')
            for b, f in WFI_FILTER_FILES.items()}


def wfi_bands(bands=('V', 'R', 'I'), response='full', columns=None, err_columns=None,
              prefix='', system='Vega'):
    """Band definitions for calibrating against ESO/MPG 2.2m WFI photometry.

    The synthetic magnitudes are Vega magnitudes, with the zero point of each band
    computed from its WFI curve and the spectrum of Vega (see vega_zero_point). The
    default columns are those of the WFI catalogue of Trumpler 14 (Trumpler14.VEGA,
    read with read_photometric_catalog): magnitudes v, r, i and errors ev, er, ei.

    :param bands: WFI bands to use, among 'V', 'R', 'I' (all within the MUSE range;
        about 1% of the I response is beyond 9350 A)
    :param response: 'full' (default) or 'filter', see read_wfi_passbands
    :param columns: dictionary band -> catalogue magnitude column (default v, r, i)
    :param err_columns: dictionary band -> catalogue magnitude error column (default
        ev, er, ei)
    :param prefix: (string) prepended to the band names, e.g. ``'WFI_'`` to tell them
        apart from other catalogues with the same bands
    :param system: photometric system of the catalogue: 'Vega' (default) or 'AB'
    :return: list of band dictionaries
    """
    pb = read_wfi_passbands(response)
    cols = dict(WFI_MAG_COLUMNS)
    if columns:
        cols.update(columns)
    ecols = dict(WFI_ERR_COLUMNS)
    if err_columns:
        ecols.update(err_columns)
    out = []
    for b in bands:
        b = str(b).upper()
        if b == 'RC':
            b = 'R'
        if b not in pb:
            raise ValueError("unknown WFI band {0!r} (use 'V', 'R', 'I')".format(b))
        out.append(make_band(prefix + b, pb[b], cols[b], system=system, err_column=ecols.get(b),
                             err_kind='mag'))
    return out


def read_photometric_catalog(filename, format=None):
    """Read a photometric catalogue from a FITS or ASCII table.

    ASCII tables may give the column names in a header line starting with '#', as in
    the WFI catalogue of Trumpler 14 (Trumpler14.VEGA). Missing magnitudes (e.g.
    99.9999) are kept: compute_flux_correction ignores those >= invalid_mag.

    :param filename: (string) table file
    :param format: (string) astropy Table format (default: 'fits' for .fits/.fit files,
        otherwise ASCII, with the column names from the header line)
    :return: Table
    """
    filename = str(filename)
    if not os.path.exists(filename):
        raise FileNotFoundError("photometric catalogue {0} not found".format(filename))
    if format is None:
        if filename.lower().endswith(('.fits', '.fit', '.fits.gz', '.fit.gz')):
            format = 'fits'
        else:
            with open(filename) as f:
                first = f.readline()
            # names in a commented header line, e.g. "# n x y RA Dec v ev ..."
            format = 'ascii.commented_header' if first.lstrip().startswith('#') else 'ascii'
    try:
        return Table.read(filename, format=format)
    except Exception as e:
        if format == 'ascii.commented_header':
            return Table.read(filename, format='ascii')
        raise ValueError("cannot read the photometric catalogue {0}: {1}".format(filename, e))


def pivot_wavelength(filt):
    """Pivot wavelength sqrt(int T lambda dlambda / int T / lambda dlambda) of a filter curve."""
    fwl, fthr = filt
    return np.sqrt(_trapz(fthr * fwl, fwl) / _trapz(fthr / fwl, fwl))


def covered_pivot_wavelength(wl, filt):
    """Pivot wavelength of the part of a filter within the wavelength grid wl.

    This is where a band offset measured from the spectra applies: it equals the pivot
    wavelength of the filter if the filter is fully covered, and moves inwards if the
    filter extends beyond the spectral range.
    """
    wl = np.asarray(wl, dtype=float)
    t = np.interp(wl, filt[0], filt[1], left=0., right=0.)
    return np.sqrt(_trapz(t * wl, wl) / _trapz(t / wl, wl))


def filter_coverage(wl, filt):
    """Fraction of the photon-weighted filter response (int T lambda) inside the range of wl."""
    fwl, fthr = filt
    total = _trapz(fthr * fwl, fwl)
    inside = (fwl >= np.nanmin(wl)) & (fwl <= np.nanmax(wl))
    if total <= 0 or inside.sum() < 2:
        return 0.0
    return float(_trapz(fthr[inside] * fwl[inside], fwl[inside]) / total)


def synthetic_flux(wl, spectra, filt, weighting='photon'):
    """Mean flux density of the spectra through a filter.

    :param wl: (array) wavelength grid [Angstrom], shape (nwl,)
    :param spectra: (array) flux densities, shape (nwl,) or (nwl, nstars)
    :param filt: (wl, throughput) filter curve
    :param weighting: 'photon' (int f T lambda / int T lambda, for photon-counting
        detectors) or 'energy' (int f T / int T)
    :return: mean flux density, scalar or shape (nstars,). Pixels where the spectrum
        is not finite are excluded from both integrals.
    """
    wl = np.asarray(wl, dtype=float)
    spectra = np.asarray(spectra, dtype=float)
    trans = np.interp(wl, filt[0], filt[1], left=0., right=0.)
    if weighting == 'photon':
        w = trans * wl
    elif weighting == 'energy':
        w = trans
    else:
        raise ValueError("weighting must be 'photon' or 'energy', not {0!r}".format(weighting))
    w = w * np.gradient(wl)
    if spectra.ndim == 1:
        spectra = spectra[:, None]
        squeeze = True
    else:
        squeeze = False
    finite = np.isfinite(spectra)
    num = np.nansum(spectra * w[:, None], axis=0)
    den = np.sum(finite * w[:, None], axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        flux = np.where(den > 0, num / den, np.nan)
    return flux[0] if squeeze else flux


def synthetic_flux_error(wl, spectra, noise, filt, weighting='photon'):
    """Uncertainty of synthetic_flux, from the per-pixel noise of the spectra.

    The pixels are assumed independent: sigma_F**2 = sum (w_i sigma_i)**2 / (sum w_i)**2,
    with the weights w_i of synthetic_flux, over the pixels where the spectrum and the
    noise are finite. Correlations between adjacent pixels (from the resampling of the
    cube) make the true error larger.

    :param wl: (array) wavelength grid [Angstrom], shape (nwl,)
    :param spectra: (array) flux densities, shape (nwl,) or (nwl, nstars)
    :param noise: (array) 1-sigma noise of the spectra, same shape
    :param filt: (wl, throughput) filter curve
    :param weighting: 'photon' or 'energy', see synthetic_flux
    :return: error of the mean flux density, scalar or shape (nstars,)
    """
    wl = np.asarray(wl, dtype=float)
    spectra = np.asarray(spectra, dtype=float)
    noise = np.asarray(noise, dtype=float)
    if noise.shape != spectra.shape:
        raise ValueError("noise has shape {0}, the spectra {1}".format(noise.shape, spectra.shape))
    trans = np.interp(wl, filt[0], filt[1], left=0., right=0.)
    w = (trans * wl if weighting == 'photon' else trans) * np.gradient(wl)
    squeeze = spectra.ndim == 1
    if squeeze:
        spectra, noise = spectra[:, None], noise[:, None]
    ok = np.isfinite(spectra)
    den = np.sum(ok * w[:, None], axis=0)
    with np.errstate(invalid='ignore'):
        num = np.sqrt(np.sum(np.where(ok, (w[:, None] * noise) ** 2, 0.), axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        err = np.where(den > 0, num / den, np.nan)
    # noise not finite where the spectrum is: the error is unknown
    bad = np.any(ok & ~np.isfinite(noise) & (w[:, None] > 0), axis=0)
    err = np.where(bad, np.nan, err)
    return err[0] if squeeze else err


def flux_to_mag(flux, zp):
    """Magnitude m = -2.5 log10(flux) - zp in the system of zp (NaN for flux <= 0)."""
    flux = np.asarray(flux, dtype=float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(flux > 0, -2.5 * np.log10(flux) - zp, np.nan)


def match_photometry(coords, phot_coords, max_sep_arcsec=0.5, unique=True):
    """Match stars to a photometric catalogue.

    :param coords: (SkyCoord) stars
    :param phot_coords: (SkyCoord) catalogue
    :param max_sep_arcsec: (float) maximum separation [arcsec]
    :param unique: (bool) if several stars match the same catalogue source, keep
        only the closest one
    :return: idx (catalogue index of the nearest source), sep_arcsec, matched (bool)
    """
    idx, sep, _ = coords.match_to_catalog_sky(phot_coords)
    sep = sep.arcsec
    matched = sep <= max_sep_arcsec
    if unique:
        for j in np.unique(idx[matched]):
            same = np.where(matched & (idx == j))[0]
            if len(same) > 1:
                matched[same[np.argsort(sep[same])[1:]]] = False
    return idx, sep, matched


def clipped_mask(x, y, sigma=3.0, maxiters=5, trend=True):
    """Iterative sigma clipping of y, optionally around a linear trend with x.

    The scatter is estimated from the median absolute deviation, so that a few
    outliers (e.g. saturated or blended stars) do not set the threshold. The
    first pass clips around the median, so that extreme outliers (e.g. a broken
    spectrum) cannot drag the linear trend, which is fitted in the later passes
    to the points kept.

    :return: (bool array) points kept
    """
    finite = np.isfinite(x) & np.isfinite(y)
    good = finite.copy()
    for it in range(maxiters):
        if good.sum() < (3 if trend else 2):
            break
        if trend and it > 0:
            model = np.polyval(np.polyfit(x[good], y[good], 1), x)
        else:
            model = np.full(y.shape, np.median(y[good]))
        resid = y - model
        r = resid[good]
        std = 1.4826 * np.median(np.abs(r - np.median(r)))
        if not np.isfinite(std) or std == 0:
            break
        new = finite & (np.abs(resid) < sigma * std)
        if np.array_equal(new, good) and (it > 0 or not trend):
            break
        good = new
    return good


def _as_mag_array(col, invalid_mag):
    a = np.ma.filled(np.ma.asarray(col, dtype=float), np.nan)
    if invalid_mag is not None:
        a = np.where(a >= invalid_mag, np.nan, a)
    return a


CATALOG_KEYS = ('table', 'bands', 'name', 'ra_col', 'dec_col', 'max_sep_arcsec', 'mag_range',
                'invalid_mag')


def _normalize_catalogs(phot_table, bands, ra_col, dec_col, max_sep_arcsec, mag_range, invalid_mag):
    """List of catalogue dictionaries (see compute_flux_correction), defaults filled in."""
    if isinstance(phot_table, (list, tuple)):
        if bands is not None:
            raise ValueError("with a list of catalogues, give the bands of each catalogue in its "
                             "'bands' entry, not in bands")
        if len(phot_table) == 0:
            raise ValueError("the list of catalogues is empty")
        cats = []
        for k, c in enumerate(phot_table):
            if not isinstance(c, dict):
                raise ValueError("catalogue {0}: each catalogue must be a dictionary with at least "
                                 "'table' and 'bands', not {1}".format(k + 1, type(c).__name__))
            cats.append(dict(c))
    else:
        cats = [{'table': phot_table, 'bands': bands}]
    for k, c in enumerate(cats):
        unknown = set(c) - set(CATALOG_KEYS)
        if unknown:
            raise ValueError("catalogue {0}: unknown keys {1} (allowed: {2})".format(
                k + 1, sorted(unknown), CATALOG_KEYS))
        if c.get('table') is None or not c.get('bands'):
            raise ValueError("catalogue {0}: 'table' and at least one band are required".format(k + 1))
        if 'name' not in c:
            c['name'] = (os.path.basename(c['table']) if isinstance(c['table'], str)
                         else ('' if len(cats) == 1 else 'cat{0}'.format(k + 1)))
        c.setdefault('ra_col', ra_col)
        c.setdefault('dec_col', dec_col)
        c.setdefault('max_sep_arcsec', max_sep_arcsec)
        c.setdefault('mag_range', mag_range)
        c.setdefault('invalid_mag', invalid_mag)
    names = [c['name'] for c in cats]
    if len(set(names)) != len(names):
        raise ValueError("catalogue names must be unique: {0}".format(names))
    return cats


def _read_catalog(table):
    if isinstance(table, (str, os.PathLike)):
        return read_photometric_catalog(table)
    return table


def compute_flux_correction(wl, spectra, coords, phot_table, bands=None,
                            ra_col='RA', dec_col='Dec', max_sep_arcsec=0.5,
                            weighting='photon', sigma=3.0, maxiters=5, clip_trend=True,
                            common_stars=True, min_stars=3, mag_range=None,
                            invalid_mag=99.0, fit_order=1, extrapolate='linear',
                            min_coverage=0.9, star_ids=None, exclude=None, noise=None,
                            min_sn_thres=1.0, max_low_sn=0.1, offset_method='median',
                            verbose=True):
    """Wavelength-dependent flux correction from broad-band photometry.

    :param wl: (array) wavelength grid of the spectra [Angstrom]
    :param spectra: (array) flux densities [erg s^-1 cm^-2 Angstrom^-1], shape (nwl, nstars)
    :param coords: (SkyCoord) coordinates of the nstars stars
    :param phot_table: (Table or string) photometric catalogue, or the name of a table
        on disk (FITS if the name ends in .fits or .fit, ASCII otherwise, see
        read_photometric_catalog); coordinates
        in degrees. To use several catalogues together, a list of dictionaries, one per
        catalogue, with keys 'table' (Table or file name) and 'bands' (its bands), and
        optionally 'name' (label, default: the file name), 'ra_col', 'dec_col',
        'max_sep_arcsec', 'mag_range' and 'invalid_mag' (default: the arguments of the
        same name). Each catalogue is matched and clipped separately (common_stars
        applies within a catalogue), and the offsets of all the bands of all the
        catalogues are fitted together. Band names must be unique across catalogues.
    :param bands: (with a single catalogue) list of band dictionaries, any filters (see make_band and
        resolve_band): 'name', 'filter' ((wl [Angstrom], throughput) arrays or a filter
        file), 'column' (magnitude column of phot_table); the synthetic magnitudes are
        Vega magnitudes by default (zero point from the filter curve and the spectrum
        of Vega, see vega_zero_point), or give 'zp' (m = -2.5 log10(F) - zp, F in
        erg s^-1 cm^-2 Angstrom^-1) or 'system' = 'AB'; optional 'mag_offset'.
        gaia_bands() returns the Gaia G, BP, RP bands, in the Vega system of the Gaia
        archive.
        With a single band the correction is grey (fit_order is set to 0).
    :param ra_col: (string) RA column of phot_table [deg]
    :param dec_col: (string) Dec column of phot_table [deg]
    :param max_sep_arcsec: (float) matching radius [arcsec]
    :param weighting: 'photon' or 'energy', see synthetic_flux
    :param sigma: (float) clipping threshold in robust standard deviations
    :param maxiters: (int) maximum clipping iterations
    :param clip_trend: (bool) clip around a linear trend of (synthetic - catalogue)
        with catalogue magnitude, instead of around the median
    :param common_stars: (bool) default True: use only the stars whose magnitudes pass
        all the selection checks (valid magnitude, mag_range, saturation, clipping) in
        all the bands of the same catalogue, ignoring bands with fewer than min_stars
        stars, so that every band of a catalogue uses the same stars. False: each band
        uses all its own stars, which gives more stars per band; mag_range then selects
        each band on its own magnitude (e.g. RP < 16.5 includes stars fainter in G and
        BP)
    :param min_stars: (int) minimum number of stars for a band to enter the fit
    :param mag_range: (bright, faint) limits on the catalogue magnitude, or a
        dictionary band name -> (bright, faint); None for no limit
    :param invalid_mag: (float) catalogue magnitudes >= this value are missing
        (e.g. 99.9999); None to disable
    :param fit_order: (int) polynomial order of dmag(lambda), at most nbands - 1
    :param extrapolate: 'linear' to evaluate the polynomial over the whole spectrum,
        'constant' to hold it fixed beyond the bluest and reddest lambda_eff
    :param min_coverage: (float) warn if less than this fraction of a filter falls
        within the spectral range (synthetic and catalogue magnitudes then differ in
        a colour-dependent way)
    :param star_ids: (sequence) identifiers of the stars, for the output table
    :param exclude: (bool array, one per star) stars not to be used, e.g. saturated
        in the spectra; they are still matched and listed in the 'stars' table
    :param noise: (array) 1-sigma noise of the spectra, same shape as spectra (e.g. the
        rms spectra), propagated to the synthetic magnitudes (synthetic_flux_error);
        None: the synthetic magnitudes have no error
    :param min_sn_thres: (float) signal-to-noise threshold for the pixels of the
        spectra (default 1). For each band, the pixels used for the synthetic magnitude
        (filter transmission > 0, finite spectrum) are checked one by one: a pixel fails
        if spectrum / noise <= min_sn_thres (or its noise is unknown). Requires noise:
        without it the check is skipped with a warning. None disables the check
    :param max_low_sn: (float) maximum fraction of the pixels used for a synthetic
        magnitude that may fail the min_sn_thres check (default 0.1). A star with a
        larger fraction in any band is discarded from the whole flux calibration (it
        still receives the correction). The fractions are in the columns
        'frac_low_sn_<band>' of the 'stars' table
    :param offset_method: band offset from the stars used: 'median' or 'weighted'
        (mean weighted by 1/dmag_err**2). In both cases the error of the offset,
        offset_err, is the dispersion of the points used (sample standard deviation,
        the 'scatter' column), not the formal error of the mean, which is given in
        offset_err_mean (1.2533 scatter / sqrt(N) for the median; 1/sqrt(sum w)
        scaled by sqrt(reduced chi2), when this exceeds 1, for the weighted mean).
        The band offsets are fitted with weights 1/offset_err
    :param verbose: (bool) print a summary
    :return: dictionary with 'factor' and 'dmag' (arrays on wl), 'poly_coeffs'
        (highest order first, dmag = numpy.polyval(poly_coeffs, lambda)), 'fit_order',
        'lambda_range' (effective wavelengths, lambda_eff, spanned by the fit), the parameters used, and
        the tables 'bands' (one row per band) and 'stars' (one row per star). The
        error of each point, dmag_err_<band> in the 'stars' table, is the quadratic sum
        of the catalogue error (mag_ref_err_<band>) and of the error of the synthetic
        magnitude propagated from noise (mag_syn_err_<band>); a missing term counts as 0.
        The 'bands' table gives, for the stars used, the median of these errors
        (median_err) and the reduced chi2 of the points around the band offset.
    """
    wl = np.asarray(wl, dtype=float)
    spectra = np.asarray(spectra, dtype=float)
    if spectra.ndim != 2 or spectra.shape[0] != len(wl):
        raise ValueError("spectra must have shape (len(wl), nstars), not {0}".format(spectra.shape))
    nstars = spectra.shape[1]
    if len(coords) != nstars:
        raise ValueError("{0} coordinates for {1} spectra".format(len(coords), nstars))
    if offset_method not in ('median', 'weighted'):
        raise ValueError("offset_method must be 'median' or 'weighted', not {0!r}".format(offset_method))
    if noise is not None:
        noise = np.asarray(noise, dtype=float)
        if noise.shape != spectra.shape:
            raise ValueError("noise has shape {0}, the spectra {1}".format(noise.shape, spectra.shape))
    if extrapolate not in ('linear', 'constant'):
        raise ValueError("extrapolate must be 'linear' or 'constant', not {0!r}".format(extrapolate))
    cats = _normalize_catalogs(phot_table, bands, ra_col, dec_col, max_sep_arcsec, mag_range,
                               invalid_mag)
    multi = len(cats) > 1
    for c in cats:
        c['bands'] = [resolve_band(b, weighting=weighting) for b in c['bands']]
    names = [b['name'] for c in cats for b in c['bands']]
    if len(set(names)) != len(names):
        raise ValueError("band names must be unique{0}: {1}; rename them, e.g. "
                         "make_band('WFI_V', ...)".format(" across catalogues" if multi else "", names))

    if exclude is None:
        exclude = np.zeros(nstars, dtype=bool)
    exclude = np.asarray(exclude, dtype=bool)
    if exclude.shape != (nstars,):
        raise ValueError("exclude has {0} values for {1} spectra".format(exclude.size, nstars))

    stars = Table()
    stars['index'] = np.arange(nstars)
    if star_ids is not None:
        stars['star_id'] = [str(s) for s in star_ids]
    stars['ra'] = coords.icrs.ra.deg
    stars['dec'] = coords.icrs.dec.deg
    # signal-to-noise check, pixel by pixel within each band: for each synthetic
    # magnitude, the fraction of the pixels used (filter transmission > 0, finite
    # spectrum) with spectrum / noise <= min_sn_thres; a star is discarded from the
    # calibration if this fraction exceeds max_low_sn in any band
    low_sn = np.zeros(nstars, dtype=bool)
    check_sn = min_sn_thres is not None
    if check_sn and noise is None:
        warnings.warn("no noise for the spectra: the signal-to-noise check "
                      "(min_sn_thres={0}) is skipped".format(min_sn_thres))
        check_sn = False
    if check_sn:
        if max_low_sn is None or not 0 <= float(max_low_sn) <= 1:
            raise ValueError("max_low_sn must be a fraction between 0 and 1, not {0!r}".format(max_low_sn))
        noise_arr = np.asarray(noise, dtype=float).reshape(spectra.shape)
        finite = np.isfinite(spectra)
        with np.errstate(invalid='ignore', divide='ignore'):
            # zero noise: infinite S/N; unknown (non-finite or negative) noise fails
            good_noise = np.isfinite(noise_arr) & (noise_arr >= 0)
            pix_ok = good_noise & np.where(noise_arr > 0, spectra / noise_arr > float(min_sn_thres),
                                           spectra > 0)
        for c in cats:
            for band in c['bands']:
                trans = np.interp(wl, band['filter'][0], band['filter'][1], left=0., right=0.)
                used_pix = finite & (trans > 0)[:, None]
                n_pix = used_pix.sum(axis=0)
                with np.errstate(invalid='ignore', divide='ignore'):
                    frac = np.where(n_pix > 0, np.sum(used_pix & ~pix_ok, axis=0) / n_pix, 1.)
                stars['frac_low_sn_' + band['name']] = frac
                low_sn |= frac > float(max_low_sn)
    stars['saturated'] = exclude
    stars['low_sn'] = low_sn
    exclude = exclude | low_sn
    stars['excluded'] = exclude
    if verbose and check_sn:
        print("  Excluded {0} stars with more than {1:.0%} of the pixels of a band at "
              "S/N <= {2:g}".format(int(low_sn.sum()), float(max_low_sn), float(min_sn_thres)))

    rows, deltas, errs, goods, cat_info = [], [], [], [], []
    for c in cats:
        label = c['name'] or 'the photometric catalogue'
        table = _read_catalog(c['table'])
        if len(table) == 0:
            raise ValueError("{0} is empty: flux correction not computed".format(label))
        missing = [col for col in [c['ra_col'], c['dec_col']] + [b['column'] for b in c['bands']]
                   if col not in table.colnames]
        if missing:
            raise ValueError("columns {0} not in {1} (columns: {2})".format(
                missing, label, table.colnames))
        phot_coords = SkyCoord(np.asarray(table[c['ra_col']], dtype=float),
                               np.asarray(table[c['dec_col']], dtype=float), unit=u.deg, frame='icrs')
        idx, sep, matched = match_photometry(coords, phot_coords, max_sep_arcsec=c['max_sep_arcsec'])
        sfx = '_' + c['name'] if multi else ''
        stars['matched' + sfx] = matched
        stars['sep_arcsec' + sfx] = np.where(matched, sep, np.nan)
        stars['phot_index' + sfx] = np.where(matched, idx, -1)
        cat_info.append({'name': c['name'], 'n_sources': len(table), 'n_matched': int(matched.sum()),
                         'ra_col': c['ra_col'], 'dec_col': c['dec_col'],
                         'max_sep_arcsec': c['max_sep_arcsec'],
                         'bands': [b['name'] for b in c['bands']]})

        cat_goods = []
        for band in c['bands']:
            name = band['name']
            filt = band['filter']
            coverage = filter_coverage(wl, filt)
            if coverage < min_coverage:
                warnings.warn("only {0:.0%} of the {1} filter response is within the spectral range "
                              "({2:.0f}-{3:.0f} A)".format(coverage, name, wl.min(), wl.max()))
            flux = synthetic_flux(wl, spectra, filt, weighting=weighting)
            msyn = flux_to_mag(flux, band['zp'])
            if noise is not None:
                ferr = synthetic_flux_error(wl, spectra, noise, filt, weighting=weighting)
                with np.errstate(invalid='ignore', divide='ignore'):
                    msyn_err = np.where(flux > 0, MAG_PER_FLUX * ferr / flux, np.nan)
            else:
                msyn_err = np.full(nstars, np.nan)
            cat = _as_mag_array(table[band['column']], c['invalid_mag'])
            ecol = band['err_column']
            if ecol is not None and ecol in table.colnames:
                e = np.ma.filled(np.ma.asarray(table[ecol], dtype=float), np.nan)
                if band['err_kind'] == 'snr':
                    with np.errstate(invalid='ignore', divide='ignore'):
                        e = np.where(e > 0, MAG_PER_FLUX / e, np.nan)
                e = np.where(e >= 0, e, np.nan)
                cat_err = np.where(matched, e[idx], np.nan)
            else:
                if ecol is not None:
                    warnings.warn("band {0}: error column {1!r} not in {2}: the catalogue errors "
                                  "are taken as 0".format(name, ecol, label))
                    ecol = None
                cat_err = np.full(nstars, np.nan)
            # catalogue magnitude of every matched star, before the selection
            mcat = np.where(matched, cat[idx], np.nan)
            mref = np.where(~exclude, mcat, np.nan)
            mr = c['mag_range']
            lim = mr.get(name) if isinstance(mr, dict) else mr
            if lim is not None:
                bright, faint = lim
                if bright is not None:
                    mref = np.where(mref >= bright, mref, np.nan)
                if faint is not None:
                    mref = np.where(mref <= faint, mref, np.nan)
            delta = msyn - mref
            good = clipped_mask(mref, delta, sigma=sigma, maxiters=maxiters, trend=clip_trend)
            # error of each point: catalogue and synthetic errors in quadrature
            if np.isfinite(msyn_err).any() or np.isfinite(cat_err).any():
                derr = np.sqrt(np.nan_to_num(msyn_err) ** 2 + np.nan_to_num(cat_err) ** 2)
                derr = np.where(np.isfinite(msyn_err) | np.isfinite(cat_err), derr, np.nan)
            else:
                derr = np.full(nstars, np.nan)
            stars['flux_syn_' + name] = flux
            stars['mag_syn_' + name] = msyn
            stars['mag_syn_err_' + name] = msyn_err
            stars['mag_cat_' + name] = mcat
            stars['mag_ref_' + name] = mref
            stars['mag_ref_err_' + name] = cat_err
            stars['dmag_err_' + name] = derr
            deltas.append(delta)
            errs.append(derr)
            cat_goods.append(good)
            rows.append({'band': name, 'catalog': c['name'], 'system': band['system'],
                         'lambda_pivot': pivot_wavelength(filt),
                         'lambda_eff': covered_pivot_wavelength(wl, filt),
                         'coverage': coverage, 'zp': band['zp'], 'err_column': ecol or '',
                         'n_matched': int(np.sum(np.isfinite(delta)))})
        if common_stars:
            # stars surviving the clipping in all the bands of this catalogue that have
            # enough stars to enter the fit (a band with too few stars, e.g. emptied by
            # mag_range, must not remove the stars of the others)
            ok = [gd.sum() >= min_stars for gd in cat_goods]
            if any(ok):
                common = np.logical_and.reduce([gd for gd, o in zip(cat_goods, ok) if o])
                cat_goods = [common if o else gd for gd, o in zip(cat_goods, ok)]
        goods.extend(cat_goods)

    for row, name, delta, derr, good in zip(rows, names, deltas, errs, goods):
        stars['used_' + name] = good
        n = int(good.sum())
        row['n_used'] = n
        row['median_err'] = row['chi2_red'] = np.nan
        if n > 0:
            d, e = delta[good], derr[good]
            have_err = bool(np.all(np.isfinite(e) & (e > 0)))
            # dispersion of the points: the error of the band offset
            row['scatter'] = float(np.std(d, ddof=1)) if n > 1 else np.nan
            row['offset_err'] = row['scatter']
            if offset_method == 'weighted' and have_err:
                w = 1. / e ** 2
                row['offset'] = float(np.sum(w * d) / np.sum(w))
                chi2 = np.sum(w * (d - row['offset']) ** 2) / (n - 1) if n > 1 else np.nan
                row['offset_err_mean'] = float(np.sqrt(1. / np.sum(w)) *
                                               (max(1., np.sqrt(chi2)) if np.isfinite(chi2) else 1.))
            else:
                if offset_method == 'weighted':
                    warnings.warn("band {0}: not all the stars used have an error: median "
                                  "offset".format(name))
                row['offset'] = float(np.median(d))
                # formal error of the median (1.2533 sigma / sqrt(N)), for reference only
                row['offset_err_mean'] = 1.2533 * row['scatter'] / np.sqrt(n) if n > 1 else np.nan
            if np.isfinite(e).any():
                row['median_err'] = float(np.nanmedian(e))
            if have_err and n > 1:
                row['chi2_red'] = float(np.sum(((d - row['offset']) / e) ** 2) / (n - 1))
        else:
            row['offset'] = row['scatter'] = row['offset_err'] = row['offset_err_mean'] = np.nan
        row['in_fit'] = n >= min_stars and np.isfinite(row['offset'])
        if not row['in_fit']:
            warnings.warn("band {0}: {1} stars (minimum {2}), excluded from the fit".format(
                name, n, min_stars))

    btab = Table(rows=rows, names=['band', 'catalog', 'system', 'lambda_pivot', 'lambda_eff',
                                   'coverage', 'zp', 'err_column', 'n_matched', 'n_used', 'offset',
                                   'offset_err', 'offset_err_mean', 'scatter', 'median_err',
                                   'chi2_red', 'in_fit'])
    infit = np.asarray(btab['in_fit'], dtype=bool)
    if not infit.any():
        raise ValueError("no band has at least {0} usable stars: flux correction not computed".format(min_stars))

    lam = np.asarray(btab['lambda_eff'][infit], dtype=float)
    off = np.asarray(btab['offset'][infit], dtype=float)
    err = np.asarray(btab['offset_err'][infit], dtype=float)
    order = int(min(fit_order, len(lam) - 1))
    if order < fit_order:
        warnings.warn("fit_order reduced from {0} to {1} ({2} bands in the fit)".format(
            fit_order, order, len(lam)))
    w = 1. / err if np.all(np.isfinite(err) & (err > 0)) else None
    coeffs = np.polyfit(lam, off, order, w=w)
    lam_eval = np.clip(wl, lam.min(), lam.max()) if extrapolate == 'constant' else wl
    dmag = np.polyval(coeffs, lam_eval)
    factor = 10. ** (0.4 * dmag)

    if verbose:
        print("Flux correction from {0} bands{1} ({2} weighting, {3} band offsets):".format(
            len(btab), " of {0} catalogues".format(len(cats)) if multi else "", weighting,
            offset_method))
        for ci in cat_info:
            print("  {0}: {1} sources, {2} stars matched within {3} arcsec".format(
                ci['name'] or 'catalogue', ci['n_sources'], ci['n_matched'], ci['max_sep_arcsec']))
        for r in btab:
            print("  {0:>6s}  lambda={1:7.1f} A  offset={2:+.4f} +/- {3:.4f} mag (dispersion; "
                  "error of the mean {4:.4f})  median err={5:.4f}  chi2_red={6:.1f}  N={7}/{8}{9}".format(
                      r['band'], r['lambda_eff'], r['offset'], r['offset_err'], r['offset_err_mean'],
                      r['median_err'], r['chi2_red'], r['n_used'], r['n_matched'],
                      '' if r['in_fit'] else '  (not in fit)'))
        print("  dmag(lambda): order {0}, coefficients {1}; factor {2:.4f} - {3:.4f}".format(
            order, ', '.join('{0:.4e}'.format(c) for c in coeffs), factor.min(), factor.max()))

    return {
        'factor': factor,
        'dmag': dmag,
        'poly_coeffs': coeffs,
        'fit_order': order,
        'lambda_range': (float(lam.min()), float(lam.max())),
        'extrapolate': extrapolate,
        'weighting': weighting,
        'max_sep_arcsec': max_sep_arcsec,
        'sigma': sigma,
        'clip_trend': clip_trend,
        'common_stars': common_stars,
        'offset_method': offset_method,
        'has_noise': noise is not None,
        'min_sn_thres': min_sn_thres if check_sn else None,
        'max_low_sn': max_low_sn if check_sn else None,
        'n_low_sn': int(low_sn.sum()),
        'catalogs': cat_info,
        'bands': btab,
        'stars': stars,
    }


CATALOG_COLORS = ('C0', 'C2', 'C3', 'C4', 'C5', 'C6')
NO_ASTROMETRY_WARNING = ('WARNING: astrometry NOT corrected - stars matched with the original '
                         'coordinates (force_without_astrometry=True)')


def _astrometry_warning(fig, result):
    """Red warning at the top of the figure if the astrometry was not corrected;
    returns the top of the area left for the axes (for tight_layout / subplots_adjust)."""
    if result.get('astrometry_corrected', True):
        return None
    fig.text(0.5, 0.995, NO_ASTROMETRY_WARNING, color='red', fontsize=13, fontweight='bold',
             ha='center', va='top')
    return 0.92
CATALOG_MARKERS = 'os^Dv<'
IMAGE_COLORS = ('red', 'deepskyblue', 'lime', 'orange', 'magenta', 'yellow')


def _catalog_names(btab, default=None):
    cats = [str(c) for c in btab['catalog']] if 'catalog' in btab.colnames else [''] * len(btab)
    if default and all(c == '' for c in cats):
        cats = [str(default)] * len(btab)
    return cats, list(dict.fromkeys(cats))


def _set_panel_limits(ax, x, y, used, offset, xmargin=5.0, ymargin=1.0):
    """Limits around the points used (x within xmargin mag, y within ymargin mag of
    their range); the number of points beyond them is written in the panel."""
    ok = np.isfinite(x) & np.isfinite(y)
    ref = ok & used
    if ref.sum() < 1:
        ref = ok
    if ref.sum() < 1:
        return
    x0, x1 = np.min(x[ref]) - xmargin, np.max(x[ref]) + xmargin
    yv = y[ref] if not np.isfinite(offset) else np.append(y[ref], offset)
    y0, y1 = np.min(yv) - ymargin, np.max(yv) + ymargin
    inside = ok & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    xs, ys = x[inside], y[inside]
    xp = max(0.05 * (xs.max() - xs.min()), 0.2)
    yp = max(0.08 * (ys.max() - ys.min()), 0.02)
    ax.set_xlim(xs.min() - xp, xs.max() + xp)
    ax.set_ylim(ys.min() - yp, ys.max() + yp)
    noff = int(np.sum(ok & ~inside))
    if noff:
        ax.text(0.02, 0.02, '{0} point{1} off scale'.format(noff, 's' if noff > 1 else ''),
                transform=ax.transAxes, fontsize=7, color='0.4')


def plot_flux_correction(result, wl, plotfile=None, title=None):
    """Diagnostic figure of the flux correction.

    One panel per band: synthetic - catalogue magnitude of each star as a function of
    its synthetic (MUSE) magnitude, with the error of each point (dmag_err, catalogue
    and synthetic errors in quadrature), the band offset and its error, and the fitted
    correction at the effective wavelength of the band. The stars used are coloured by
    catalogue, the clipped ones are open grey circles, and those excluded beforehand
    (saturated in the cube, low signal-to-noise ratio, or outside mag_range) grey
    crosses.

    Bottom panel: the band offsets at their effective wavelengths and the fitted
    correction dmag(lambda), with the multiplicative factor on the right axis.

    :param result: dictionary returned by compute_flux_correction
    :param wl: (array) wavelength grid of the spectra
    :param plotfile: (string) output file; None to leave the figure open
    :return: matplotlib Figure
    """
    import matplotlib.pyplot as plt
    btab, stars = result['bands'], result['stars']
    nb = len(btab)
    cats, cat_order = _catalog_names(btab, result.get('catalog'))
    color = {c: CATALOG_COLORS[k % len(CATALOG_COLORS)] for k, c in enumerate(cat_order)}
    marker = {c: CATALOG_MARKERS[k % len(CATALOG_MARKERS)] for k, c in enumerate(cat_order)}
    ncol = min(nb, 4)
    nrow = int(np.ceil(nb / ncol))
    fig = plt.figure(figsize=(4.2 * max(ncol, 2), 3.8 * nrow + 4.5))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1] * nrow + [1.25])
    lam_all = np.asarray(btab['lambda_eff'], dtype=float)
    dmag_band = np.interp(lam_all, wl, result['dmag'])

    def col(prefix, name):
        key = prefix + name
        return np.asarray(stars[key], dtype=float) if key in stars.colnames else np.full(len(stars), np.nan)

    for k, row in enumerate(btab):
        ax = fig.add_subplot(gs[k // ncol, k % ncol])
        name, cname = str(row['band']), cats[k]
        msyn = col('mag_syn_', name)
        mref = col('mag_ref_', name)
        mcat = col('mag_cat_', name)
        derr = col('dmag_err_', name)
        delta = msyn - mref
        used = np.asarray(stars['used_' + name], dtype=bool)
        clipped = np.isfinite(delta) & ~used
        excluded = np.isfinite(msyn - mcat) & ~np.isfinite(mref)
        if excluded.any():
            ax.plot(msyn[excluded], (msyn - mcat)[excluded], 'x', color='0.7', ms=5,
                    label='saturated / low S/N / outside mag_range')
        if clipped.any():
            ax.errorbar(msyn[clipped], delta[clipped], yerr=derr[clipped], fmt='o', mfc='none',
                        mec='0.5', ecolor='0.75', ms=4, lw=0.8, label='clipped')
        if used.any():
            ax.errorbar(msyn[used], delta[used], yerr=derr[used], fmt=marker[cname], color=color[cname],
                        ms=4, lw=0.8, capsize=0, label='used (N={0})'.format(int(used.sum())))
        if np.isfinite(row['offset']):
            ax.axhline(row['offset'], color='k', lw=1, label='band offset')
            if np.isfinite(row['offset_err']):
                ax.axhspan(row['offset'] - row['offset_err'], row['offset'] + row['offset_err'],
                           color='k', alpha=0.12, lw=0, label='$\\pm$ dispersion')
        ax.axhline(dmag_band[k], color='C1', lw=1, ls='--',
                   label='fit at {0:.0f} $\\AA$'.format(lam_all[k]))
        # axis ranges from the stars used, so that a broken spectrum (synthetic
        # magnitudes of -50) does not squash the panel; the points off scale are counted
        _set_panel_limits(ax, msyn, msyn - mcat, used, row['offset'])
        ax.set_xlabel('{0} synthetic (MUSE) [mag]'.format(name))
        ax.set_ylabel('synthetic - catalogue [mag]')
        c2 = row['chi2_red'] if 'chi2_red' in btab.colnames else np.nan
        chi = ', $\\chi^2_\\nu$={0:.1f}'.format(c2) if np.isfinite(c2) else ''
        ax.set_title('{0}{1}: {2:+.3f} $\\pm$ {3:.3f}{4}'.format(
            name, ' ({0})'.format(cname) if len(cat_order) > 1 else '', row['offset'],
            row['offset_err'], chi), fontsize=10)
        ax.legend(fontsize=6.5)

    ax = fig.add_subplot(gs[nrow, :])
    infit = np.asarray(btab['in_fit'], dtype=bool)
    off, err = np.asarray(btab['offset'], dtype=float), np.asarray(btab['offset_err'], dtype=float)
    for cname in cat_order:
        sel = infit & (np.array(cats) == cname)
        if sel.any():
            ax.errorbar(lam_all[sel], off[sel], yerr=err[sel], fmt=marker[cname], color=color[cname],
                        ms=7, capsize=3, label=cname or 'band offsets')
    if (~infit).any():
        ax.plot(lam_all[~infit], off[~infit], 'x', color='0.5', ms=8, label='not in fit')
    for x, y, name in zip(lam_all, off, btab['band']):
        if np.isfinite(y):
            ax.annotate(str(name), (x, y), textcoords='offset points', xytext=(6, 6), fontsize=8)
    lo, hi = result['lambda_range']
    ax.plot(wl, result['dmag'], color='C1', lw=1.5,
            label='fitted correction, order {0}'.format(result['fit_order']))
    ax.axvspan(wl.min(), lo, color='0.9', lw=0)
    ax.axvspan(hi, wl.max(), color='0.9', lw=0, label='outside the fitted bands '
               '({0})'.format(result.get('extrapolate', 'linear')))
    ax.set_xlim(wl.min(), wl.max())
    ax.set_xlabel('effective wavelength [$\\AA$]')
    ax.set_ylabel('dmag = synthetic - catalogue [mag]')
    sec = ax.secondary_yaxis('right', functions=(lambda m: 10. ** (0.4 * m),
                                                 lambda f: 2.5 * np.log10(np.clip(f, 1e-6, None))))
    sec.set_ylabel('flux correction factor')
    ax.legend(fontsize=8, loc='best')
    ax.set_title('Band offsets ({0}; error bars: dispersion of the points) and fitted '
                 'correction'.format(result.get('offset_method', 'median')), fontsize=10)
    top = _astrometry_warning(fig, result)
    if title:
        fig.suptitle(title, y=0.96 if top else 0.98)
    fig.tight_layout(rect=(0, 0, 1, top if top else 1))
    if plotfile:
        fig.savefig(plotfile)
        plt.close(fig)
    return fig


def plot_flux_correction_stars(result, images, wcs, plotfile=None, title=None,
                               circle_radius_arcsec=1.0):
    """Images of the field side by side, with the stars used by each catalogue.

    The stars used in at least one band of a catalogue are drawn as open circles,
    one colour and radius per catalogue (radius circle_radius_arcsec, increasing by
    half of it for each further catalogue, so that the circles of a star used by
    several catalogues do not overlap); the stars excluded as saturated are marked
    with cyan crosses, those with spectra of low signal-to-noise ratio with magenta
    plus signs.

    :param result: dictionary returned by compute_flux_correction
    :param images: list of (2-d array, label), e.g. [(data_v, 'V'), (data_i, 'I')]
    :param wcs: celestial WCS of the images, consistent with the star coordinates of
        the result (the corrected WCS after the astrometric correction)
    :param plotfile: (string) output file; None to leave the figure open
    :param circle_radius_arcsec: (float) radius of the circles of the first catalogue
    :return: matplotlib Figure
    """
    import matplotlib.pyplot as plt
    from astropy.visualization import simple_norm
    from astropy.wcs.utils import proj_plane_pixel_scales
    btab, stars = result['bands'], result['stars']
    cats, cat_order = _catalog_names(btab, result.get('catalog'))
    ra, dec = np.asarray(stars['ra'], dtype=float), np.asarray(stars['dec'], dtype=float)
    x, y = wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    pixscale = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.
    excluded = np.asarray(stars['excluded'], dtype=bool) if 'excluded' in stars.colnames \
        else np.zeros(len(stars), dtype=bool)
    # saturated stars and stars with spectra of low signal-to-noise ratio (older results
    # have only 'excluded', the saturated stars)
    saturated = np.asarray(stars['saturated'], dtype=bool) if 'saturated' in stars.colnames \
        else excluded
    low_sn = np.asarray(stars['low_sn'], dtype=bool) if 'low_sn' in stars.colnames \
        else np.zeros(len(stars), dtype=bool)
    n = len(images)
    fig = plt.figure(figsize=(7.5 * n, 8.3))
    for k, (image, label) in enumerate(images):
        ax = fig.add_subplot(1, n, k + 1, projection=wcs)
        image = np.asarray(image, dtype=float)
        finite = np.isfinite(image)
        norm = simple_norm(image[finite], 'sqrt', percent=92.0) if finite.any() else None
        ax.imshow(np.where(finite, image, np.nan), cmap='Greys', origin='lower', norm=norm,
                  interpolation='nearest')
        for j, cname in enumerate(cat_order):
            bands = [str(b) for b, c in zip(btab['band'], cats) if c == cname]
            used = np.logical_or.reduce([np.asarray(stars['used_' + b], dtype=bool) for b in bands])
            r = circle_radius_arcsec * (1. + 0.5 * j) / pixscale
            colr = IMAGE_COLORS[j % len(IMAGE_COLORS)]
            for xi, yi in zip(x[used], y[used]):
                ax.add_patch(plt.Circle((xi, yi), r, fill=False, edgecolor=colr, lw=1.0))
            ax.plot([], [], 'o', mfc='none', mec=colr, ms=9,
                    label='{0}: {1} stars used ({2})'.format(cname or 'catalogue', int(used.sum()),
                                                            ', '.join(bands)))
        if saturated.any():
            ax.plot(x[saturated], y[saturated], 'x', color='cyan', ms=7, mew=1.0,
                    label='saturated in the cube, not used ({0})'.format(int(saturated.sum())))
        if low_sn.any():
            ax.plot(x[low_sn], y[low_sn], '+', color='magenta', ms=7, mew=1.0,
                    label='low S/N (>{0:.0%} of the pixels of a band at S/N <= {1:g}), '
                          'not used ({2})'.format(float(result.get('max_low_sn') or 0.),
                                                  float(result.get('min_sn_thres') or 0.),
                                                  int(low_sn.sum())))
        ny, nx = image.shape
        ax.set_xlim(-0.5, nx - 0.5)
        ax.set_ylim(-0.5, ny - 0.5)
        ax.set_xlabel('RA')
        ax.set_ylabel('Dec')
        ax.set_title('{0} band'.format(label) if len(str(label)) <= 3 else str(label))
        ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.09), frameon=False)
    top = _astrometry_warning(fig, result)
    if title:
        fig.suptitle(title, y=0.95 if top else 0.98)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86 if top else 0.92, bottom=0.2, wspace=0.25)
    if plotfile:
        fig.savefig(plotfile)
        plt.close(fig)
    return fig
