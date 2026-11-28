"""Physical constants used across the package (CODATA 2018 via scipy)."""

from scipy.constants import physical_constants

HARTREE_TO_EV = physical_constants["Hartree energy in eV"][0]
HARTREE_TO_KCAL = 627.5094740631
#: Chemical accuracy, 1 kcal/mol expressed in Hartree (~1.6 mHa).
CHEMICAL_ACCURACY = 1.0 / HARTREE_TO_KCAL
