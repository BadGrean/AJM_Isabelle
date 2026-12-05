import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from numpy import deg2rad
from tqdm import tqdm

import model
import fast_coefs
from environment import Environment
from model import Yacht
from plots import plot_maneuvers
from sailing import Helm, measure

# Wiatr: False = jak w oryginalnym model.py (~20 m/s), True = scenariusz ~10 m/s (patrz na model.true_wind)
model.WIND_FIX = False
fast_coefs.install()   # ~6x szybciej, wynik identyczny; zakomentowanie = liczenie bez poprawki wiatru

# Plan manewrów: (czas [s], kurs [°, CCW od osi x], sposób zmiany halsu: 'auto' | 'tack' | 'gybe')
# Wiatr wieje z północy (z kierunku 90°): kurs 45° = bajdewind lewym halsem, 135° = prawym.
SCHEDULE = [
    (30, 45, "auto"),    # ostrzenie do bajdewindu (lewy hals)
    (150, 135, "auto"),  # zwrot przez sztag -> bajdewind prawym halsem
    (300, 240, "auto"),  # odpadanie do baksztagu (prawy hals)
    (420, 300, "auto"),  # zwrot przez rufę -> baksztag lewym halsem
    (540, 0, "auto"),    # ostrzenie do półwiatru
    (620, 90, "auto"),   # kurs prosto w wiatr -> przycięty do bajdewindu (45°)
]


def main():
    environment = Environment.createFromJson('data/trasa1.json')
    yacht = Yacht(environment)
    yacht.dt = 1
    yacht.tk = 750
    helm = Helm()
    pending = list(SCHEDULE)

    for t, y, u in tqdm(yacht, total=yacht.countSteps()):
        m = measure(environment, t, y.state)
        while pending and t >= pending[0][0]:
            _, course, via = pending.pop(0)
            helm.set_course(deg2rad(course), m, via)
        u.rudderAngle, u.sailAngle = helm(t, m, yacht.dt)

    yacht.save()
    fig, ax = yacht.plotMap()
    fig, axs = yacht.plotCourse()
    fig, axs = yacht.plotSpeed()
    fig, axs = plot_maneuvers(yacht, helm, f"{environment.scenarioName}, WIND_FIX={model.WIND_FIX}")
    fig.savefig(f"results/manewry_windfix_{model.WIND_FIX}.png", dpi=120)
    plt.show()


if __name__ == '__main__':
    main()
