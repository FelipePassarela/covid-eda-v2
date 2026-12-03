from typing import Annotated

from pydantic import Field

# NumPy's legacy RandomState, used by the CV splitters and OptunaSearchCV,
# accepts integer seeds in the unsigned 32-bit range.
type RandomSeed = Annotated[int, Field(ge=0, lt=2**32)]
