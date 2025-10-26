from PIL import Image
from json import load
from region import Region, REGION_PATH
from dacite import from_dict

REGION: Region = from_dict(data_class=Region, data=load(open(REGION_PATH)))
IN_PATH = "fullscreen.png"
OUT_PATH = "cutout.png"

image = Image.open(IN_PATH)
box = (REGION.x, REGION.y, REGION.x + REGION.width, REGION.y + REGION.height)
cutout = image.crop(box)
cutout.save(OUT_PATH)
print(f"Saved cutout to {OUT_PATH}")
