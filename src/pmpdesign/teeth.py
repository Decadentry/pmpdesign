"""Tooth numbering and the reference partial-mouth protocols.

The package works internally with the 28 permanent teeth excluding third molars, in a fixed order
(FDI 17..11, 21..27, 37..31, 41..47), which is the order of NHANES Universal tooth numbers 2-15, 18-31.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

#: The 28 teeth (FDI two-digit notation) in internal column order.
TEETH_FDI: tuple[int, ...] = (
    17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27,
    37, 36, 35, 34, 33, 32, 31,
    41, 42, 43, 44, 45, 46, 47,
)

#: NHANES / ADA Universal numbers for the same 28 teeth, same order.
TEETH_UNIVERSAL: tuple[int, ...] = (*range(2, 16), *range(18, 32))

_FDI_INDEX = {t: i for i, t in enumerate(TEETH_FDI)}
UNIVERSAL_TO_FDI = dict(zip(TEETH_UNIVERSAL, TEETH_FDI, strict=True))
FDI_TO_UNIVERSAL = {v: k for k, v in UNIVERSAL_TO_FDI.items()}

#: Interproximal sites recorded by NHANES 2009-2014 (letter codes used in OHXPER variable names).
INTERPROXIMAL_SITES: tuple[str, ...] = ("D", "S", "P", "A")  # disto-facial, mesio-facial, disto-, mesio-lingual
ALL_SITES: tuple[str, ...] = ("D", "M", "S", "P", "L", "A")


def tooth_index(fdi: int) -> int:
    """Column index (0-27) of an FDI tooth number; raises ValueError for third molars or invalid numbers."""
    try:
        return _FDI_INDEX[int(fdi)]
    except (KeyError, ValueError, TypeError):
        raise ValueError(
            f"{fdi!r} is not one of the 28 permanent teeth (FDI 11-17, 21-27, 31-37, 41-47)"
        ) from None


def parse_teeth(spec: str | Iterable[int]) -> tuple[int, ...]:
    """Parse '47,27,17' (or an iterable of ints) into a validated tuple of FDI numbers, order kept.

    Duplicates raise ValueError, so a protocol always has as many distinct teeth as it lists.
    """
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.replace(";", ",").replace(" ", ",").split(",") if p.strip()]
        try:
            items = [int(p) for p in parts]
        except ValueError:
            raise ValueError(f"could not parse tooth list {spec!r}; use FDI numbers like 16,26,36") from None
    else:
        items = [int(t) for t in spec]
    if not items:
        raise ValueError("empty tooth list")
    for t in items:
        tooth_index(t)
    if len(set(items)) != len(items):
        raise ValueError(f"duplicate teeth in {items}")
    return tuple(items)


class Protocol:
    """A partial-mouth protocol: index teeth, optional substitutes, and which sites are examined.

    Parameters
    ----------
    name: label used in tables.
    teeth: FDI index teeth.
    substitutes: optional {index tooth: substitute tooth}; used only when the index tooth is missing.
    sites: site letters examined on each selected tooth (default: the 4 interproximal sites).
    """

    def __init__(
        self,
        name: str,
        teeth: Sequence[int],
        substitutes: dict[int, int] | None = None,
        sites: Sequence[str] = INTERPROXIMAL_SITES,
    ) -> None:
        self.name = name
        self.teeth = parse_teeth(teeth)
        self.substitutes = {int(k): int(v) for k, v in (substitutes or {}).items()}
        for k, v in self.substitutes.items():
            tooth_index(k)
            tooth_index(v)
            if k not in self.teeth:
                raise ValueError(f"substitute given for {k}, which is not an index tooth")
        bad = [s for s in sites if s not in ALL_SITES]
        if bad or not sites:
            raise ValueError(f"unknown site codes {bad}; use {ALL_SITES}")
        self.sites = tuple(sites)

    @property
    def k(self) -> int:
        return len(self.teeth)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Protocol({self.name!r}, teeth={list(self.teeth)}, substitutes={self.substitutes})"


#: WHO Community Periodontal Index adult index teeth (10 teeth, scored per sextant).
CPI = Protocol("CPI index teeth", (17, 16, 11, 26, 27, 36, 37, 31, 46, 47))

#: Ramfjord teeth with the usual substitution of the adjacent tooth when missing.
RAMFJORD = Protocol(
    "Ramfjord (with substitutes)",
    (16, 21, 24, 36, 41, 44),
    substitutes={16: 17, 21: 11, 24: 25, 36: 37, 41: 31, 44: 45},
)

#: The unified XGBoost-SHAP protocol published by Lin et al., J Dent Res 2026 (abstract).
LIN2026 = Protocol("Lin et al. 2026 published list", (47, 27, 17, 26, 37, 16, 42, 46, 36, 41))

#: LightGBM 10-tooth list released with the authors' reproduction code (Lin et al. 2026; tenth tooth 25).
LIN2026_LGB = Protocol("Lin et al. 2026 LGB10 list", (47, 27, 17, 26, 37, 16, 42, 46, 36, 25))

#: The 10-tooth "modified Ramfjord" set used as a reference in the authors' reproduction code.
RAMFJORD10 = Protocol("Modified Ramfjord, 10 teeth (Lin et al. code)", (14, 16, 21, 24, 26, 34, 36, 41, 44, 46))

#: All 28 teeth = the full-mouth reference (third molars excluded, as in NHANES 2009-2014).
FULL_MOUTH = Protocol("Full mouth (28 teeth)", TEETH_FDI)

REFERENCE_PROTOCOLS: dict[str, Protocol] = {
    "cpi": CPI,
    "ramfjord": RAMFJORD,
    "lin2026": LIN2026,
    "lin2026lgb": LIN2026_LGB,
    "ramfjord10": RAMFJORD10,
    "full": FULL_MOUTH,
}

__all__ = [
    "ALL_SITES", "CPI", "FDI_TO_UNIVERSAL", "FULL_MOUTH", "INTERPROXIMAL_SITES", "LIN2026", "LIN2026_LGB", "Protocol",
    "RAMFJORD10",
    "RAMFJORD", "REFERENCE_PROTOCOLS", "TEETH_FDI", "TEETH_UNIVERSAL", "UNIVERSAL_TO_FDI", "parse_teeth",
    "tooth_index",
]
