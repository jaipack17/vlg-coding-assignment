# Question 2: Circle class, use pi from the math module
# (a) store the radius in _radius, access it through a property radius
# (b) setter raises ValueError('Radius shall be non-negative') if negative
#     __init__(self, radius=1.0) must use the setter
# (c) get_area() returns pi * r^2
# (d) __str__() gives Circle(radius=3)

from math import pi

class Circle:
    def __init__(self, radius=1.0):
        self.radius = radius

    @property
    def radius(self):
        return self._radius

    @radius.setter
    def radius(self, value):
        if value < 0:
            raise ValueError('Radius shall be non-negative')
        self._radius = value

    def get_area(self):
        return pi * self._radius**2

    def __str__(self):
        return "Circle(radius=" + str(self._radius) + ")"