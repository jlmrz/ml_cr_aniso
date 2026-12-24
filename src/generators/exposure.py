from abc import ABC, abstractmethod
from astropy import units as u
from astropy.coordinates import CartesianRepresentation, SkyCoord
import numpy as np
from typing import List, Optional


class Exposure(ABC):
    """
    abstract class for exposure
    """
    @property
    def energy_dependent(self):
        return True

    @abstractmethod
    def eq_exposure(self, ra_deg, dec_deg, energy_EeV=0):
        """
        :param ra_deg: Right ascension in degrees
        :param dec_deg:  Declination in degrees
        :param energy_EeV:  event energy in EeV

        :return: relative exposure calculated for equatorial coordinates
        """
        pass

    def gal_exposure(self, l: List[float], b: List[float], energy_EeV: float = 0):
        """
        :param l: longitude in degrees
        :param b: latitude in degrees
        :param energy_EeV:  event energy in EeV
        :return: relative exposure calculated for galactic coordinates
        """
        c = SkyCoord(l=l * u.degree, b=b * u.degree, frame='galactic')
        icrs = c.icrs
        ra = icrs.ra/u.degree
        dec = icrs.dec/u.degree
        return self.eq_exposure(ra, dec, energy_EeV=energy_EeV)


class GeometricExposure(Exposure):
    """
    pure geometric exposure at certain latitude implementation
    see page 6 of https://arxiv.org/pdf/astro-ph/0004016.pdf

    Energy efficiency for Pierre Auger is ~ 1 for E > 1 EeV thus consideration is not necessary
    see page 6 of https://arxiv.org/pdf/2109.13400

    Energy efficiency for Telescope Array is ~ 1 for E > 10^{18.8}
    see pages 2-3 of https://doi.org/10.22323/1.358.0298
    """
    def __init__(self, detector_latitude_deg, max_theta_deg):
        """
        :param detector_latitude_deg: geographic latitude of the detector in degrees
        :param max_theta_deg: maximal zenith angle for the observations in degrees
        """
        self._cos_max_theta = np.cos(max_theta_deg * np.pi / 180)
        self._sin_detector_lat = np.sin(detector_latitude_deg * np.pi / 180)
        self._cos_detector_lat = np.cos(detector_latitude_deg * np.pi / 180)
        # Only declination matters. Rotate the Galactic basis once per detector.
        basis = CartesianRepresentation(np.eye(3) * u.one)
        self._icrs_z = SkyCoord(basis, frame="galactic").icrs.cartesian.z.value

    @property
    def energy_dependent(self):
        return False

    def gal_exposure(self, l, b, energy_EeV=0):
        """Geometric exposure for Galactic longitude and latitude in degrees."""
        lon = np.deg2rad(l, dtype=np.float64)
        lat = np.deg2rad(b, dtype=np.float64)
        if np.any(np.abs(lat) > np.pi / 2):
            raise ValueError("Galactic latitude must be between -90 and 90 degrees")

        # The ICRS z component of a unit direction is sin(declination).
        x, y, z = self._icrs_z
        sin_dec = np.cos(lat) * (x * np.cos(lon) + y * np.sin(lon)) + z * np.sin(lat)
        dec_deg = np.rad2deg(np.arcsin(np.clip(sin_dec, -1.0, 1.0)))
        return self.eq_exposure(None, dec_deg, energy_EeV=energy_EeV)

    def eq_exposure(
            self,
            ra_deg: Optional[List[float]],
            dec_deg: List[float],
            energy_EeV: Optional[List[float]] = None
    ) -> np.ndarray:
        """
        :param ra_deg: vector containing right ascension in degrees
        :param dec_deg: vector containing declination in degrees
        :return: relative exposure vector calculated for equatorial coordinates
        """
        dec = np.array(dec_deg) * np.pi / 180
        cos_dec = np.cos(dec)
        sin_dec = np.sin(dec)

        xi = (self._cos_max_theta - self._sin_detector_lat * sin_dec) / (cos_dec * self._cos_detector_lat)
        alpha_m = np.arccos(np.clip(xi, -1.0, 1.0))
        exposure = np.sin(alpha_m)*self._cos_detector_lat*cos_dec + alpha_m*self._sin_detector_lat*sin_dec
        return exposure


def create_exposure(args):
    if args.exposure == 'TA':
        return GeometricExposure(detector_latitude_deg=39.2969, max_theta_deg=55)
    if args.exposure == 'Auger':
        return GeometricExposure(detector_latitude_deg=-35.4666648, max_theta_deg=80)
    elif args.exposure == 'uniform':
        return None
    else:
        assert False, 'unknown exposure'
