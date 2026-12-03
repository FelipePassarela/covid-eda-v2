from typing import Annotated

from annotated_types import Ge, Lt

# NumPy's legacy RandomState accepts integer seeds in the unsigned 32-bit range.
type RandomSeed = Annotated[int, Ge(0), Lt(2**32)]

RANDOM_STATE: RandomSeed = 42
