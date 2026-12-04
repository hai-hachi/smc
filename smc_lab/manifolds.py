"""Exact two-dimensional projections of the six study sliding surfaces.

Not every two-surface manifold can be drawn in a 2D robot-error chart.
We select the coordinates needed for the algebraic s2=0 surface and
label the derivative-dependent or omitted s1 surface separately.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Projection:
    x_field: str
    y_field: str
    y_degrees: bool
    slope: float
    y_coefficient: float  # s2 = y_coefficient * (y - slope*x)
    equation: str
    caption: str


def projected_manifold(controller: str, lam: float, mu: float) -> Projection:
    """Return an EXACT representation of s2=0 in its natural error plane.

    theta on the plot is converted from radians to degrees *after*
    evaluating the line; 'slope' is in original model units.
    """
    if controller in ("I.3","II.2"):
        return Projection(
            "ey","etheta",True,-lam,1.0,
            "s₂ = eθ + λ eᵧ = 0",
            "The s₂ manifold is exact in this (eᵧ,eθ) view. "
            "s₁ uses eₓ or its derivative, so it is not a fixed line in this plane.")
    if controller in ("I.4","II.3"):
        return Projection(
            "ex","etheta",True,-lam,1.0,
            "s₂ = eθ + λ eₓ = 0",
            "The s₂ manifold is exact in this (eₓ,eθ) view. "
            "s₁ uses eᵧ or its derivative and is not a fixed line here.")
    if controller=="I.5":
        if mu==0: raise ValueError("mu cannot be zero")
        return Projection(
            "ex","ey",False,-1.0/mu,mu,
            "s₂ = eₓ + μeᵧ = 0",
            "The s₂ manifold is exact in this (eₓ,eᵧ) view. "
            "s₁ involves heading-rate error and is not a fixed line here.")
    if controller=="II.4":
        return Projection(
            "ex","ey",False,-mu,1.0,
            "s₂ = eᵧ + μeₓ = 0",
            "The s₂ manifold is exact in this (eₓ,eᵧ) view. "
            "s₁ = eθ = 0 is outside this two-dimensional plane.")
    raise ValueError(f"Unknown controller {controller}")


def saturation_bands(enabled:bool,phi1:float,phi2:float):
    """Return strips |s1|<=phi1, |s2|<=phi2 or None when disabled."""
    if not enabled:
        return None
    if phi1<=0 or phi2<=0:
        raise ValueError("Boundary layer widths must be positive")
    return ((-phi1,phi1),(-phi2,phi2))
