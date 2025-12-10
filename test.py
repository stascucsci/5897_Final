from util import *

@dataclass
class Results:
    time_of_epidemic_peak: float
    epidemic_peak_size: float

    def __add__(self, other:Self):
        return Results(
            time_of_epidemic_peak = self.time_of_epidemic_peak + other.time_of_epidemic_peak,
            epidemic_peak_size = self.epidemic_peak_size + other.epidemic_peak_size,
        )

    def __truediv__(self, other:float):
        return Results(
            time_of_epidemic_peak=self.time_of_epidemic_peak/other,
            epidemic_peak_size=self.epidemic_peak_size/other,
        )

t = -1
@scache
def func():
    import random
    print("RUNNING")
    global t
    t += 1
    a = 4
    if t:
        print("0")
        return [T(T(0,1), Results(0, 0), Results(10, 10))]
    else:
        print("1")
        return [T(T(0,1), Results(1, 1), Results(12, 12))]
    return [Results(random.random(),random.random()), Results(random.random(),random.random())]

func.clear()
# func.run()
func.run()
# print(func())