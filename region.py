from dataclasses import dataclass

REGION_PATH = "region.json"

@dataclass
class Region:
    x: int
    y: int
    width: int
    height: int
