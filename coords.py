from mouse import LEFT, RIGHT, get_position, wait
import json
from region import Region, REGION_PATH

boxW, boxH = 200, 100

wait(LEFT)
pos = get_position()

x1, y1 = get_position()
print(f"Top-left: ({x1}, {y1})")

wait(RIGHT)
x2, y2 = get_position()
print(f"Bottom-right: ({x2}, {y2})")

w, h = x2 - x1, y2 - y1
print(f"Region = (x={x1}, y={y1}, w={w}, h={h})")

x, y = min(x1, x2), min(y1, y2)
w, h = abs(x2 - x1), abs(y2 - y1)

region = Region(x=x, y=y, width=w, height=h)

with open(REGION_PATH, "w") as f:
    json.dump(region.__dict__, f, indent=2)

print(f"Saved region to {REGION_PATH}")
