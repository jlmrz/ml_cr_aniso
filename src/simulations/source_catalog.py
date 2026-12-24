"""Shared simulation and training catalog (Galactic degrees, spectrum grid in Mpc)."""

import argparse
import os


# The Auger candidates in table order. Keep the grid distance as a filename string.
SOURCE_DATA = {
    "NGC4945": (305.272020, 13.339998, "3.5"),
    "CenA": (309.515900, 19.417300, "3.5"),
    "M81": (142.091817, 40.900053, "3.5"),
    "CircinusGalaxy": (311.325977, -3.807854, "4.0"),
    "NGC5194": (104.851595, 68.560702, "7.5"),
    "NGC4258": (138.319691, 68.842395, "7.5"),
    "NGC1068": (172.103702, -51.933789, "10.5"),
    "NGC6221": (329.738768, -9.572654, "11.5"),
    "NGC6300": (328.491558, -14.052275, "13.0"),
    "NGC5643": (321.442860, 15.027954, "13.0"),
    "NGC3998": (138.172334, 60.063349, "14.5"),
    "NGC4941": (308.805657, 57.174319, "15.0"),
    "NGC4138": (147.304940, 71.403851, "16.0"),
    "M87": (283.777700, 74.491200, "16.5"),
    "NGC7314": (27.134887, -59.742932, "16.5"),
    "NGC4117": (149.074439, 71.716327, "17.0"),
    "NGC4102": (138.078537, 63.072269, "18.5"),
    "NGC5033": (98.058507, 79.448009, "18.5"),
    "NGC3718": (147.014786, 60.216764, "18.5"),
    "NGC3079": (157.809932, 48.359931, "19.0"),
    "FornaxA": (240.162700, -56.689800, "20.0"),
    "NGC4388": (279.121961, 74.335520, "20.0"),
    "NGC1052": (182.019483, -57.925472, "21.5"),
}


# The two SimProp scenarios share a grid. CenA and M81 share one spectrum.
SIMPROP_DISTANCES = {
    "NGC4945": "3.4",
    "CenA": "3.6",
    "M81": "3.6",
    "CircinusGalaxy": "4.2",
    "NGC5194": "7.5",
    "NGC4258": "7.6",
}
SIMPROP_SCENARIOS = {"simprop_auger_scenario1", "simprop_auger_scenario2"}
scenarios = set(os.environ.get("SCENARIOS", "").split())
use_simprop = bool(scenarios & SIMPROP_SCENARIOS)
if use_simprop:
    if not scenarios <= SIMPROP_SCENARIOS:
        raise ValueError("Run SimProp and other scenarios separately")
    SOURCE_DATA = {
        name: (*SOURCE_DATA[name][:2], distance)
        for name, distance in SIMPROP_DISTANCES.items()
    }


# Older sources remain available by explicit ID, outside the Auger selection.
ALL_SOURCE_DATA = dict(
    SOURCE_DATA,
    M82=(141.4095, 40.5670, "3.5"),
    NGC2146=(135.65342275, 24.89625603, "13.0"),
    NGC2655=(134.923512, 32.688444, "22.0"),
)


# These banks already exist in the analysis dataset for both scenarios
# and all five seeds. Match the distance as well as the source name.
COMPLETE = {
    ("CenA", "3.5"),
    ("CircinusGalaxy", "4.0"),
    ("NGC5643", "13.0"),
    ("M87", "16.5"),
    ("FornaxA", "20.0"),
}


def spectra():
    """One input per distance, even when several directions share a spectrum."""
    by_distance = {}
    for name, (_, _, distance) in SOURCE_DATA.items():
        by_distance.setdefault(distance, []).append(name)
    for distance, names in by_distance.items():
        yield ",".join(names), distance


def pending_sources(gmf):
    if use_simprop:
        yield from SOURCE_DATA
        return
    for name, (_, _, distance) in SOURCE_DATA.items():
        if (name, distance) in COMPLETE:
            continue
        if gmf == "kstt" and (name, distance) == ("NGC4945", "3.5"):
            continue
        yield name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listing", choices=("spectra", "jf", "kstt"))
    args = parser.parse_args()
    if args.listing == "spectra":
        for names, distance in spectra():
            print(f"{names}:{distance}")
    else:
        for name in pending_sources(args.listing):
            print(name)
