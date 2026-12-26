# Question 3: Cylinder class, inherits from Circle
# Start with: from circle import Circle
# (a) __init__(self, radius=1.0, height=1.0) calls super() first, then sets height
# (b) get_area() returns total surface area 2 * pi * r * (r + h)
# (c) get_volume() returns pi * r^2 * h, use super().get_area() for the base

from circle import Circle
from math import pi

class Cylinder(Circle):
    def __init__(self, radius=1.0, height=1.0):
        super().__init__(radius)
        self.height = height

    def get_area(self):
        return 2*pi*self._radius*(self._radius + self.height)

    def get_volume(self):
        return super().get_area()*self.height