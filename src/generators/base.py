import logging

import numpy as np
import healpy as hp

from omegaconf import DictConfig
from sys import stderr
from abc import ABC, abstractmethod
from typing import Optional, List, Union, Generator
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset
from tensorflow.keras.utils import Sequence

from argparse import Namespace
from astropy.coordinates import SkyCoord
from astropy import units as u

from .exposure import create_exposure, Exposure
from .utils import f_sampler, load_src_sample, source_data, load_turbulence_src_samples


def smear_xyz(xyz: np.ndarray, sigma_deg: float, rng: np.random.Generator,
              nside: int) -> np.ndarray:
    """Perturb each unit vector in its tangent plane, then snap to HEALPix RING."""
    if sigma_deg == 0:
        return xyz.copy()

    # Choose the least aligned axis so the tangent basis also works at the poles.
    ref = np.eye(3)[np.argmin(np.abs(xyz), axis=1)]
    u = np.cross(xyz, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(xyz, u)

    a, b = rng.normal(0, np.deg2rad(sigma_deg), size=(2, len(xyz), 1))
    r = np.hypot(a, b)
    # The spherical exponential map uses sin(r)/r, including its limit at r=0.
    shifted = xyz * np.cos(r) + (a * u + b * v) * np.sinc(r / np.pi)
    pix = hp.vec2pix(nside, *shifted.T, nest=False)
    return np.stack(hp.pix2vec(nside, pix, nest=False), axis=1)


class BaseGenerator(ABC):
    """
    Base class for generator.
    """
    def __init__(
            self,
            args: Namespace | DictConfig,
            deterministic: Optional[bool] = None,
            seed: int = 0,
            n_samples: Optional[int] = None,
            return_frac: bool = False,
            suffix: str = '',
            sources: Optional[List[str]] = None,
            mixture: Optional[list] = None,
            add_iso: Optional[bool] = None,
            sampler: Union[str, Generator[tuple[int, int]], int] = "auto",
            batch_size: Optional[int] = None,
            mfs: Optional[List[str]] = None,
            turbulence_seeds: Optional[List[int]] = None,
            event_labels: bool = False
    ) -> None:

        self.exposure: Exposure = create_exposure(args)
        self.n_bins_lgE = 1
        # Keep the legacy NumPy sequence for existing Monte Carlo runs, but
        # never let a validation or test pass rewind another generator.
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        sigma = getattr(args, "angular_smearing_deg", 0.0)
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not np.isfinite(sigma) or sigma < 0:
            raise ValueError("angular_smearing_deg must be a finite non-negative number")
        self.angular_smearing_deg = float(sigma)
        self._smearing_rng = self._make_smearing_rng(seed)

        if sampler == "auto":
            self.sampler = f_sampler(args, rng=self.rng)
        elif sampler == 0:
            self.sampler = None  # isotropy
        else:
            self.sampler = sampler

        self.return_frac = return_frac
        self.sigmaLnE = args.sigmaLnE
        self.logEmin = np.log(args.EminData) if args.EminData is not None else  np.log(args.Emin)

        if add_iso is None:
            self.add_iso = args.f_src_min > 0 or not args.log_sample
        else:
            self.add_iso = add_iso

        self.__args = args
        self.sources = sources if sources is not None else self.__args.source_id.split(',')
        self.exclude_energy = args.exclude_energy

        if n_samples is None:
            n_samples = args.n_samples

        if deterministic is None:
            deterministic = args.deterministic

        self.deterministic = deterministic

        self._batch_size = batch_size if batch_size is not None else args.batch_size
        self.n_batches = int(np.ceil(n_samples / self._batch_size))
        self.n_samples = n_samples

        batch_size = int(np.round(n_samples / self.n_batches))
        if self.add_iso:
            batch_size = (batch_size//2)*2  # make sure batch_size is divisible of 2

        if batch_size != self._batch_size:
            print('batch size adjusted to ', batch_size, file=stderr)
            self._batch_size = batch_size

        self.Neecr = args.Neecr
        # self.coordinates = []  # x,y,z,log(E)
        self.source_weights = None

        fE, lnE = self._load_iso_flux(args.data_dir)
        idx = np.where(lnE >= self.logEmin - 3 * self.sigmaLnE)[0]
        self.lnE_iso = lnE[idx]
        self.p_iso = fE[idx]
        self.p_iso /= np.sum(self.p_iso)

        self.turbulence_samples = args.turbulence_samples
        self.turbulence_seeds = turbulence_seeds
        self.variants = []
        self.mfs = list(mfs)
        self._setup(mixture=mixture, suffix=suffix, sources=sources)

        self.Nside = args.Nside
        self.threshold = args.threshold
        self.event_labels = event_labels

    def _make_smearing_rng(self, seed):
        # A separate stream keeps the same energies, source choices and background.
        if self.angular_smearing_deg == 0:
            return None
        return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))

    def _reseed(self, seed):
        # f_sampler holds a reference to self.rng, so reseed it in place.
        self.rng.seed(seed)
        self._smearing_rng = self._make_smearing_rng(seed)

    def _setup(self, mixture:  Union[list, None], suffix: str, sources: list):

        self.num_sources = len(self.sources)

        if self.sampler is None:
            return

        if mixture:
            assert len(mixture) == len(self.sources),  'inconsistent mixture fractions'
            self.source_weights = np.asarray(mixture) / np.sum(mixture)

        if self.turbulence_samples:
            samples = load_turbulence_src_samples(
                args=self.__args,
                sources=self.sources,
                mfs=self.mfs,
                seeds=self.turbulence_seeds,
                suffix=suffix,
            )
        else:
            samples = (
                (
                    gmf,
                    None,
                    list(load_src_sample(
                        self.__args,
                        suffix=suffix,
                        sources=self.sources,
                        mf=gmf,
                    )),
                )
                for gmf in self.mfs
            )

        print('Samples in setup:', samples)

        for gmf, turbulence_seed, data_list in samples:
            variant_coordinates = []
            variant_exposure = []

            for data in data_list:

                # for data in data_list:
                #     if self.turbulence_samples:
                #         n_turb_samples = data.shape[-1]
                #         turbulence_id = np.random.choice(n_turb_samples, size=1)
                        # Sample from-source events for particular realization of turbulent GMF
                #         data = data[:, :, turbulence_id].squeeze()

                # 2. Find non-zero lines, i.e., those with Z>0:
                # data = data[data[:, 5] > 0]
                # through creation of coordinates and points_exposure.
                # Filtering invalid entries
                data = data[data[:, 5] > 0]

                if len(data) < self.__args.Neecr:
                    logging.warning('src_sample data size is less then Neecr')
                if len(data) < self.__args.Neecr//2:
                    assert False, 'src_sample data size is less then Neecr/2'

                l_deg = data[:, 1]
                b_deg = data[:, 0]
                energy = data[:, 6]
                src_cells_file = data[:, 7].astype(np.int32)
                src_cells_cur_grid = hp.ang2pix(
                        self.__args.Nside, l_deg, b_deg, lonlat=True
                    )
                if np.sum(src_cells_file != src_cells_cur_grid) > 0:
                    logging.warning(f'healpix grid index check failed. Map will be converted to Nside={self.__args.Nside})')

                l_deg, b_deg = hp.pix2ang(self.__args.Nside, src_cells_cur_grid, lonlat=True)

                c = SkyCoord(l=l_deg * u.degree, b=b_deg * u.degree, frame='galactic')
                xyz = np.array(c.galactic.cartesian.xyz).transpose()
                x4 = np.log(energy).reshape((-1,1))
                coordinates = np.hstack((xyz, x4))  # x,y,z,(E/EeV)^-2
                variant_coordinates.append(coordinates)

                if self.exposure is not None:
                    # TODO: take into account exposure energy dependence for iso component
                    assert not self.exposure.energy_dependent, "exposure energy dependece not supported in unbinned mode"

                    points_exposure = self.exposure.gal_exposure(l_deg, b_deg, energy)
                    tot_exposure = np.sum(points_exposure)
                    if tot_exposure == 0:
                        raise ValueError('exposure in the direction of source is equal to 0')

                    n_non_zero_points = np.sum(points_exposure > 0)
                    if n_non_zero_points < self.Neecr:
                        logging.warning(f'number of nonzero exposure points is {n_non_zero_points}')
                    points_exposure /= tot_exposure
                    variant_exposure.append(points_exposure)

            self.variants.append((
                variant_coordinates,
                variant_exposure,
            ))

    def _load_iso_flux(self, data_dir: str) -> tuple[np.ndarray, np.ndarray]:
        iso_path = (
                Path(data_dir)
                / "ISO"
                / "model_spectra"
                / self.__args.spectrum_scenario
                / "weighted"
                / "iso1.0"
        )

        if not iso_path.is_file():
            raise FileNotFoundError(f"Isotropic spectrum not found: {iso_path}")

        iso_flux = np.atleast_2d(np.loadtxt(iso_path))

        # format of TransportCR code with 74 columns. Nuclear fluxes are columns 11:67.
        if iso_flux.shape[1] == 74:
            nuclear_flux = iso_flux[:, 11:67]
        elif iso_flux.shape[1] == 57:  # KKOS format
            nuclear_flux = iso_flux[:, 1:]
        else:
            raise ValueError(
                f"{iso_path} has {iso_flux.shape[1]} columns; expected 57 or 74"
            )

        E = iso_flux[:, 0] / 1e18  # EeV
        fE = np.sum(nuclear_flux, axis=1) / E
        lnE = np.log(E)

        return fE, lnE

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @abstractmethod
    def __getitem__(self, idx):
        pass

    @abstractmethod
    def __len__(self):
        pass

    def _generate_single_sample(self, index: int) -> tuple[np.ndarray, float]:
        """
        Method for generating single map.
        """

        rng = self.rng
        if self.sampler is None or (self.add_iso and index % 2 == 0):
            Nsrc = 0
            Niso = self.Neecr
        else:
            Nsrc, Niso = self.sampler.__next__()

        coordinates = None
        file_idx = 0

        if Nsrc > 0:
            coordinates_bank, exposure_bank = self.variants[
                rng.randint(len(self.variants))   # choosing random (gmf + random seed) variant
            ]
            if self.source_weights is not None:  # mixture of events from different sources in one sample
                sampled_src = rng.choice(len(self.source_weights), Nsrc, p=self.source_weights)
                counts = zip(*np.unique(sampled_src, return_counts=True))
                # This mode does not support multisource-classification yet # TODO:
                # unique_sources = list(np.unique(sampled_src))

            else:  # samples, containing events from single source
                f_idx = 0
                if len(coordinates_bank) > 1:
                    f_idx = rng.randint(0, len(coordinates_bank))  # select random file (random source)
                counts = [(f_idx, Nsrc)]

            for file_idx, n_src in counts:
                base_coordinates = coordinates_bank[file_idx]

                log_energies = (
                        base_coordinates[:, 3]
                        + rng.randn(len(base_coordinates)) * self.sigmaLnE
                )

                idxs = np.where(log_energies >= self.logEmin)[0]

                coordinates = base_coordinates[idxs].copy()
                coordinates[:, 3] = log_energies[idxs]

                if len(idxs) < n_src // 2 + 1:
                    assert False, 'too few points to sample from'

                if exposure_bank:
                    p = exposure_bank[file_idx][idxs]
                    p /= np.sum(p)
                    src_sample = rng.choice(
                        len(coordinates), n_src, p=p, replace=True
                    )
                else:
                    src_sample = rng.choice(
                        len(coordinates), n_src, replace=True
                    )
                coordinates = coordinates[src_sample]
                # Draw independently for repeated events, after exposure selection.
                if self._smearing_rng is not None:
                    coordinates[:, :3] = smear_xyz(
                        coordinates[:, :3], self.angular_smearing_deg, self._smearing_rng, self.Nside
                    )
                source_labels = np.ones(len(coordinates), dtype=int)

        if Niso > 0:
            if self.exposure is None:
                # A sample of events from the isotropic background
                lon_iso = rng.uniform(-np.pi, np.pi, Niso)
                lat_iso = np.arccos(rng.uniform(-1, 1, Niso)) - np.pi / 2.
            else:
                n_iso_points = 10 * (Niso + 1)
                lon_iso = rng.uniform(-np.pi, np.pi, n_iso_points)
                lat_iso = np.arccos(rng.uniform(-1, 1, n_iso_points)) - np.pi / 2.
                p = self.exposure.gal_exposure(lon_iso * 180 / np.pi, lat_iso * 180 / np.pi)
                p /= np.sum(p)
                idxs = rng.choice(n_iso_points, Niso, p=p, replace=True)
                lon_iso = lon_iso[idxs]
                lat_iso = lat_iso[idxs]

            lnE = np.array([])
            while len(lnE) < Niso:
                lnE_cur = rng.choice(self.lnE_iso, Niso, p=self.p_iso, replace=True)
                lnE_cur += rng.randn(len(lnE_cur)) * self.sigmaLnE
                lnE = np.concatenate((lnE, lnE_cur[lnE_cur >= self.logEmin]))
            lnE = lnE[:Niso]

            # Since currently we use generated healpix maps for source events we also convert iso events to
            # healpix coordinates and back to prevent classifier to learn that only source events are located
            # in the healpix cell coordinates
            # Also we emulate final angular resolution in this way
            iso_cells = hp.ang2pix(
                self.__args.Nside, np.rad2deg(lon_iso), np.rad2deg(lat_iso), lonlat=True
            )
            lon_deg, lat_deg = hp.pix2ang(self.__args.Nside, iso_cells, lonlat=True)

            c = SkyCoord(l=lon_deg * u.degree, b=lat_deg * u.degree, frame='galactic')
            xyz = np.array(c.galactic.cartesian.xyz).transpose()
            x4 = lnE.reshape((-1, 1))
            iso_coordinates = np.hstack((xyz, x4))  #
            iso_labels = np.zeros(len(iso_coordinates), dtype=int)

            if coordinates is None:
                coordinates = iso_coordinates
            else:
                coordinates = np.concatenate((coordinates, iso_coordinates), axis=0)

        E = np.exp(coordinates[:, 3])
        coordinates[:, 3] = 1000 / (E * E)  # x,y,z, 1000 * (E/EeV)^-2

        event_labels = np.concatenate([
                    source_labels if Nsrc > 0 else np.array([], dtype=int),
                    iso_labels if Niso > 0 else np.array([], dtype=int)
                ])

        if self.num_sources > 1:
            answers = np.zeros(self.num_sources+1)
            if Nsrc > 0:
                answers[file_idx+1] = Nsrc / self.Neecr
            else:
                answers[0] = 1  # isotropic map

        else:
            answers = Nsrc / self.Neecr

        if not self.return_frac:
            answers = (answers > self.threshold)

        if self.exclude_energy:
            coordinates = coordinates[:, :3]

        if self.event_labels:
            answers = event_labels

        return coordinates, answers


class SampleGeneratorTorch(BaseGenerator, Dataset):
    """
    Sample generator for pytorch.Dataset class.
     NOTE: __getitem__ returns a single map

     n_batches:
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._worker_seed = None

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:

        worker = torch.utils.data.get_worker_info()
        if worker is not None:
            # DataLoader workers inherit identical copies of the dataset RNG.
            if self.deterministic:
                self._reseed([self.seed, index])
            elif self._worker_seed != worker.seed:
                self._worker_seed = worker.seed
                self._reseed([self.seed, worker.seed & 0xffffffff, worker.seed >> 32])
        elif self.deterministic and index == 0:
            self._reseed(self.seed)

        feature, answer = self._generate_single_sample(index=index)

        return torch.from_numpy(feature.astype(np.float32)), torch.tensor(answer, dtype=torch.float32)

    def __len__(self) -> int:
        return self.n_samples


class SampleGeneratorKeras(BaseGenerator, Sequence):
    """
    Sample generator for keras.Sequence
     NOTE: __getitem__ returns batch of maps
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        Sequence.__init__(self)

    def __getitem__(self, batch_i: int) -> tuple[np.ndarray, np.ndarray]:
        if self.deterministic and batch_i == 0:
            self._reseed(self.seed)

        answers = []
        batch = []
        for i in range(self.batch_size):
            feature, answer = self._generate_single_sample(index=i)
            answers.append(answer)
            batch.append(feature)

        batch = np.stack(batch, axis=0)
        answers = np.stack(answers, axis=0)
        return batch, answers

    def __len__(self) -> int:
        return self.n_batches
