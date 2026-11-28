from xml.etree import ElementTree

import pygame as py

from checkpoint import Checkpoint


def load_tiled_track(path):
    root = ElementTree.parse(path).getroot()
    size = (int(root.get("width")), int(root.get("height")))
    settings = {
        prop.get("name"): prop.get("value")
        for prop in root.findall("properties/property")
    }
    course = {
        obj.get("name"): obj for obj in root.findall("objectgroup[@name='Course']/object")
    }
    route = course["Route"]
    origin_x, origin_y = float(route.get("x")), float(route.get("y"))
    points = []
    for pair in route.find("polygon").get("points").split():
        x, y = map(float, pair.split(","))
        points.append((x + origin_x, y + origin_y))
    points = smooth_route(points)
    road_width = int(settings["road_width"])

    artwork = py.Surface(size)
    artwork.fill(settings["ground_color"])
    draw_road(artwork, points, road_width + 14, settings["edge_color"])
    draw_road(artwork, points, road_width, "#353942")

    border = py.Surface(size, py.SRCALPHA)
    border.fill((255, 255, 255, 255))
    draw_road(border, points, road_width, (0, 0, 0, 0))

    start = tuple(float(course["Start"].get(axis)) for axis in ("x", "y"))
    finish = object_rect(course["Finish"])
    for row in range(2):
        for x in range(0, finish.width, 8):
            color = "#e3e4e5" if (x // 8 + row) % 2 == 0 else "#21232a"
            py.draw.rect(
                artwork, color,
                (finish.x + x, finish.top + row * 6, min(8, finish.width - x), 6),
            )

    gates = root.findall("objectgroup[@name='Checkpoints']/object")
    gates.sort(key=lambda gate: int(gate.get("name")))
    checkpoints = [
        Checkpoint(*object_rect(gate), int(gate.get("name"))) for gate in gates
    ]
    return artwork, py.mask.from_surface(border), start, finish, checkpoints


def object_rect(obj):
    return py.Rect(*(round(float(obj.get(key))) for key in ("x", "y", "width", "height")))


def smooth_route(points):
    for _ in range(3):
        rounded = []
        for (x, y), (next_x, next_y) in zip(points, points[1:] + points[:1]):
            rounded.extend((
                (0.75 * x + 0.25 * next_x, 0.75 * y + 0.25 * next_y),
                (0.25 * x + 0.75 * next_x, 0.25 * y + 0.75 * next_y),
            ))
        points = rounded
    return [(round(x), round(y)) for x, y in points]


def draw_road(surface, points, width, color):
    py.draw.lines(surface, color, True, points, width)
    for point in points:
        py.draw.circle(surface, color, point, width // 2)
