"Sterowanie jachtem: czujniki, wybieranie żagla, regulator kursu, zwroty"

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy import cos, sin, log, deg2rad

import model
from model import par, StateStructure


def wrap(angle):

    "Kąt do przedziału [-pi, pi)"

    return (angle + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- czujniki
@dataclass(frozen=True)
class Measurements:
    psi: float       # kompas [rad]
    r: float         # żyroskop, prędkość kątowa odchylenia [rad/s]
    phi: float       # przechył [rad] (IMU)
    speed: float     # prędkość wzdłużna u [m/s] (GPS + kompas)
    drift: float     # prędkość poprzeczna v [m/s] (GPS + kompas, dryf)
    p: float         # prędkość kątowa przechyłu [rad/s] (żyroskop)
    awa: float       # kąt wiatru pozornego [rad] (wiatromierz na topie)
    aws: float       # prędkość wiatru pozornego [m/s]
    twa: float       # kąt wiatru rzeczywistego względem dziobu [rad]
    tws: float       # prędkość wiatru rzeczywistego [m/s]
    wind_from: float  # skąd wieje wiatr rzeczywisty, CCW od osi x [rad]


def measure(environment, t: float, s: StateStructure) -> Measurements:

    "Emulacja czujników. Wiatr pozorny liczony tak samo jak w model.X_dot_ext"

    vt, alpha_w = model.true_wind(environment._windModel(t))
    v_t = np.array([vt * cos(alpha_w), vt * sin(alpha_w), 0.0])
    v_tw = log(abs(par['z_s']) * cos(s.phi) / par['h0']) / log(par['h1'] / par['h0']) * v_t
    R1 = np.array([[cos(-s.psi), -sin(-s.psi), 0], [sin(-s.psi), cos(-s.psi), 0], [0, 0, 1]])
    R2 = np.array([[1, 0, 0], [0, cos(-s.phi), -sin(-s.phi)], [0, sin(-s.phi), cos(-s.phi)]])
    v_tb = R2 @ R1 @ v_tw
    v_aw = v_tb - np.array([s.u, s.v, 0.0]) - np.cross([s.p, 0.0, s.r], [par['xs'], par['ys'], par['zs']])
    wind_from = wrap(alpha_w + np.pi)
    return Measurements(
        psi=s.psi, r=s.r, phi=s.phi, speed=s.u, drift=s.v, p=s.p,
        awa=float(np.arctan2(v_aw[1], -v_aw[0])),
        aws=float(np.hypot(v_aw[0], v_aw[1])),
        twa=float(wrap(wind_from - s.psi)),
        tws=float(vt),
        wind_from=float(wind_from),
    )


# -------------------------------------------------- żagiel
@dataclass
class SailTrim:

    "Wybieranie żagla w stronę wiatru."

    attack: float = deg2rad(35)
    sail_min: float = deg2rad(0)
    sail_max: float = deg2rad(70)
    heel_max: float = deg2rad(25)
    k_heel: float = 1.0          # [rad luzu / (rad przechyłu * s)]
    ease_return: float = deg2rad(2)   # [rad/s] powrót luzu do zera
    rate_max: float = deg2rad(10)     # [rad/s] serwo szotów
    tau_awa: float = 5.0              # [s] filtr kąta wiatru pozornego
    ease: float = 0.0
    _awa_f: float | None = None
    _sail: float | None = None

    def target(self, awa: float) -> float:
        return float(np.clip(abs(awa) - self.attack, self.sail_min, self.sail_max))

    def __call__(self, m: Measurements, dt: float, override: float | None = None,
                 rate: float | None = None) -> float:
        heel_excess = abs(m.phi) - self.heel_max
        if heel_excess > 0:
            self.ease += self.k_heel * heel_excess * dt
        else:
            self.ease -= self.ease_return * dt
        self.ease = float(np.clip(self.ease, 0.0, np.pi / 2))

        a = abs(m.awa)
        self._awa_f = a if self._awa_f is None else self._awa_f + (a - self._awa_f) * min(dt / self.tau_awa, 1.0)
        if override is None:
            # luzowanie ma sens tylko do sail_max (dalej rośnie siła boczna)
            base = self.target(self._awa_f)
            cmd = min(base + self.ease, max(base, self.sail_max))
        else:
            cmd = override
        cmd = float(np.clip(cmd, 0.0, np.pi / 2))
        if self._sail is None:
            self._sail = cmd
        step = (rate or self.rate_max) * dt
        self._sail = float(np.clip(cmd, self._sail - step, self._sail + step))
        return self._sail


# -------------------------------------------------- ster
@dataclass
class HeadingController:

    "Regulator kursu PI z harmonogramem wzmocnienia od prędkości."

    k_nomoto: float = 0.12
    omega_c: float = 0.3       # [rad/s] pasmo pętli kursu
    omega_i: float = 0.02      # [rad/s] całkowanie (kompensacja nawietrzności żagla)
    u_min: float = 1.0         # poniżej tej prędkości ster traci skuteczność
    rudder_max: float = deg2rad(30)    # dalej płetwa przeciąga się i rośnie opór
    rate_max: float = deg2rad(20)      # [rad/s] serwo steru
    integral: float = 0.0
    rudder: float = 0.0

    def __call__(self, psi_ref: float, r_ref: float, m: Measurements, dt: float) -> float:
        e = wrap(psi_ref - m.psi)
        K = self.k_nomoto * max(m.speed, self.u_min)
        cmd = (r_ref + self.omega_c * e + self.omega_i * self.integral) / K
        # anti-windup: nie całkuj, gdy ster jest nasycony w kierunku błędu
        if abs(cmd) < self.rudder_max or np.sign(e) != np.sign(cmd):
            self.integral += e * dt
        return self.move(float(np.clip(cmd, -self.rudder_max, self.rudder_max)), dt)

    def move(self, cmd: float, dt: float) -> float:
        """Serwo steru z ograniczeniem prędkości."""
        step = self.rate_max * dt
        self.rudder = float(np.clip(cmd, self.rudder - step, self.rudder + step))
        return self.rudder


@dataclass
class Helm:

    "Sternik: generator zadanego kursu + manewry zwrotu"

    heading: HeadingController = field(default_factory=HeadingController)
    sail: SailTrim = field(default_factory=SailTrim)
    no_go: float = deg2rad(45)         
    axis_band: float = deg2rad(15)
    turn_rate: float = deg2rad(4)
    tack_rate: float = deg2rad(8)      
    tack_min_speed: float = 1.5
    gybe_sheet: float = deg2rad(0)
    gybe_zone: float = deg2rad(150)    # |twa| powyżej -> żagiel wybierany do osi, obrót czeka
    gybe_sheet_rate: float = deg2rad(20)  # [rad/s] szybkie wybieranie przy zwrocie przez rufę
    gybe_max_wind: float = 15.0        # [m/s] powyżej: 'auto' wybiera zwrot przez sztag
    stall_speed: float = 0.8           # [m/s]
    stall_time: float = 5.0            # [s]
    recover_twa: float = deg2rad(70)
    recover_speed: float = 1.5         # [m/s]

    psi_ref: float | None = None
    target: float | None = None
    direction: int = 0                 # +1 w lewo (CCW), -1 w prawo, 0 trzymaj kurs
    maneuver: str = "hold"             # hold / turn / tack / gybe / recover
    log: list = field(default_factory=list)
    _slow_time: float = 0.0
    _remaining: float = 0.0

    def clamp_to_sailable(self, course: float, wind_from: float, prefer_twa_sign: float) -> float:
        
        twa = wrap(wind_from - course)
        if abs(twa) >= self.no_go:
            return wrap(course)
        sign = np.sign(twa) if abs(twa) >= self.axis_band else prefer_twa_sign
        return wrap(wind_from - sign * self.no_go)

    def set_course(self, course: float, m: Measurements, via: str = "auto"):
        """via: 'auto' | 'tack' | 'gybe'."""
        current_side = np.sign(m.twa) or 1.0
        course = self.clamp_to_sailable(course, m.wind_from, current_side)
        if self.psi_ref is None:
            self.psi_ref = m.psi
        new_side = np.sign(wrap(m.wind_from - course)) or current_side
        delta = wrap(course - self.psi_ref)

        if new_side == current_side:
            kind = "turn"
            # obrót nie może przechodzić przez linię wiatru (ani dziobem, ani rufą)
            to_wind_bow = wrap(m.wind_from - self.psi_ref)
            passes = 0 < to_wind_bow / delta < 1 if delta != 0 else False
            to_wind_stern = wrap(m.wind_from + np.pi - self.psi_ref)
            passes |= 0 < to_wind_stern / delta < 1 if delta != 0 else False
            if passes:
                delta = delta - np.sign(delta) * 2 * np.pi
        else:
            if via == "auto":
                upwind = abs(m.twa) < np.pi / 2
                if upwind:
                    via = "tack" if m.speed >= self.tack_min_speed else "gybe"
                else:
                    via = "gybe" if m.tws <= self.gybe_max_wind else "tack"
            # przez sztag: obrót w stronę wiatru (dziób przechodzi przez wiatr)
            towards_wind = np.sign(wrap(m.wind_from - self.psi_ref))
            want = towards_wind if via == "tack" else -towards_wind
            if np.sign(delta) != want:
                delta = delta + want * 2 * np.pi
            kind = via
        self.target = wrap(course)
        self.direction = int(np.sign(delta)) if abs(delta) > 1e-6 else 0
        self._remaining = abs(delta)
        self.maneuver = kind if self.direction else "hold"

    def __call__(self, t: float, m: Measurements, dt: float) -> tuple[float, float]:
        """Zwraca (rudderAngle, sailAngle)."""
        if self.psi_ref is None:
            self.psi_ref = m.psi
        if self._recovering(m, dt):
            rudder = self.heading.move(0.0, dt)
            sail = self.sail(m, dt, override=np.pi / 2)
            self.log.append((t, self.psi_ref, self.maneuver, m.twa))
            return rudder, sail

        r_ref = 0.0
        in_gybe_zone = self.maneuver == "gybe" and abs(m.twa) > self.gybe_zone
        # przy zwrocie przez rufę czekaj z obrotem, aż żagiel będzie wybrany
        wait = in_gybe_zone and (self.sail._sail or 0.0) > self.gybe_sheet + deg2rad(2)
        if self.direction and not wait:
            rate = self.tack_rate if self.maneuver == "tack" else self.turn_rate
            step = min(rate * dt, self._remaining)
            self.psi_ref = wrap(self.psi_ref + self.direction * step)
            self._remaining -= step
            r_ref = self.direction * rate if self._remaining > 0 else 0.0
            if self._remaining <= 1e-9:
                self.direction, self.maneuver = 0, "hold"

        rudder = self.heading(self.psi_ref, r_ref, m, dt)

        override, rate = None, None
        if in_gybe_zone:
            override, rate = min(self.sail.target(m.awa), self.gybe_sheet), self.gybe_sheet_rate
        sail = self.sail(m, dt, override, rate)
        self.log.append((t, self.psi_ref, self.maneuver, m.twa))
        return rudder, sail

    def _recovering(self, m: Measurements, dt: float) -> bool:
        if self.maneuver != "recover":
            self._slow_time = self._slow_time + dt if m.speed < self.stall_speed else 0.0
            if self._slow_time < self.stall_time:
                return False
            self.maneuver, self.direction = "recover", 0
            return True
        if abs(m.twa) > self.recover_twa and m.speed > self.recover_speed:
            # po odpadnięciu i nabraniu prędkości: powrót do zadanego kursu
            self.maneuver, self._slow_time = "hold", 0.0
            self.psi_ref, self.heading.integral = m.psi, 0.0
            if self.target is not None:
                self.set_course(self.target, m)
            return False
        return True
