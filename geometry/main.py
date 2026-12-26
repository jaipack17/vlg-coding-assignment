# Question 4: Main program
# Start with imports of Point, Circle and Cylinder
# (a) p1 = (1, 2), p2 = (4, 6): print p1 + p2, p1 * 3 and the distance
# (b) create Circle(3), print its area
# (c) create Cylinder(3, 5), print its surface area and volume
# (d) create Circle(-1) inside try/except, print the error message
#
# Expected output (two decimal places):
# p1 + p2 = (5, 8)
# p1 * 3 = (3, 6)
# Distance = 5.00
# Circle area = 28.27
# Cylinder surface area = 150.80
# Cylinder volume = 141.37
# Radius shall be non-negative

from point import Point
from circle import Circle
from cylinder import Cylinder

p1 = Point(1, 2)
p2 = Point(4, 6)

print("p1 + p2 =", p1 + p2)
print("p1 * 3 =", p1 * 3)
print("Distance =", format(p1.distance_to(p2), ".2f"))

c = Circle(3)
print("Circle area =", format(c.get_area(), ".2f"))

d = Cylinder(3, 5)
print("Cylinder surface area =", format(d.get_area(), ".2f"))
print("Cylinder volume =", format(d.get_volume(), ".2f"))

try:
    e = Circle(-1)
except ValueError as error:
    print(error)