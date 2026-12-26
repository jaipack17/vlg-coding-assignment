# Question 1: Point class, a 2D point (x, y)
# (a) __init__(self, x=0, y=0) creates x and y
# (b) __str__() returns a string like (1, 2)
# (c) __add__() adds two points, returns a new Point
# (d) __mul__() multiplies by a number k, returns a new Point
# (e) distance_to(self, other) returns the distance between two points

import math

class Point:
    def __init__(self, x=0, y=0):
        self.x = x
        self.y = y

    def __str__(self):
        return "(" + str(self.x) + ", " + str(self.y) + ")"

    def __add__(self, other):
        return Point(self.x + other.x, self.y + other.y)

    def __mul__(self, k):
        return Point(self.x * k, self.y * k)

    def distance_to(self, other):
        return math.sqrt((other.x - self.x)**2 + (other.y - self.y)**2)
    