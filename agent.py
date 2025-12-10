from copy import deepcopy
import numpy as np
from dataclasses import dataclass
from disease import *
import copy
from util import *
from typing import Self

SimulationTime = float
SUSCEPTIBLE = autoEnum()
INFECTED = autoEnum()
RECOVERED = autoEnum()
HOME = autoEnum()


@dataclass
class Travel:
    start_time: float
    duration: float
    origin: int

    def should_return(self, t):
        return self.start_time + self.duration < t


class QuarantinePolicy:
    def attempt_end(self, t: SimulationTime, a: "Agent"):
        raise NotImplementedError


class AlwaysReleaseOnEnd(QuarantinePolicy):
    def attempt_end(self, t: SimulationTime, a: "Agent"):
        return True


class ExtendIfPositive(QuarantinePolicy):
    def __init__(self, extend_duration):
        self.extend_duration = extend_duration

    def attempt_end(self, t: SimulationTime, a: "Agent"):
        if a.test_result(t):
            a.quarantine.until += self.extend_duration
            return False
        return True


@dataclass
class Quarantine:
    until: float
    end_policy: QuarantinePolicy

    def attempt_end(self, t:SimulationTime, a: "Agent"):
        if self.end_policy.attempt_end(t, a):
            a.quarantine = None
            return True
        return False

    def should_end(self, t:SimulationTime):
        return self.until < t


class Agent:
    def __init__(self):
        self.state = SUSCEPTIBLE
        self.disease: Disease = None
        self.travel: Travel = None
        self.quarantine = None
        self._n_contacted_per_step = 0

    def infect(self, disease):
        self.state = INFECTED
        self.disease = disease

    def viral_load(self, t):
        return self.disease.viral_load(t) if self.state == INFECTED else 0

    def is_quarantined(self, t):
        return self.quarantine is not None

    def is_infectious(self, t):
        return self.disease.is_infectious(t) if self.state == INFECTED and not self.is_quarantined(t) else False

    def test_result(self, t):
        return self.disease.test_result(t) if self.state == INFECTED else False

    def should_recover(self, t:SimulationTime):
        return t - self.disease.time_of_infection >= self.disease.time_last_detectable

    def __repr__(self):
        return self.state


class Population:
    def __init__(self, id, N):
        self.id = id
        self.agents = [Agent() for _ in range(N)]
        self.quarantined: list[Agent] = []
        self.test_on_entry = False
        self.quarantine_end_policy = AlwaysReleaseOnEnd()
        self.entry_quarantine_duration = 0


class World:
    def __init__(self, N_pops, N_per_pop, disease):
        self.disease = disease
        self.contacts = 15
        self.travel_prob = 1 / 100  # people per day
        gamma = (1 / self.disease.typical_infection_duration)
        beta = self.disease.R0 * gamma
        self.transmission_prob = beta
        self.pops:list[Population] = [Population(i, N_per_pop) for i in range(N_pops)]
        self.test_parameters = None

    def outbreak(self, size, pop_id=0, t=0):
        for i in range(size):
            self.disease.infect(t, self.pops[pop_id].agents[i])


def random_except(frm: int, to: int, exclude: int):
    v = int(np.random.uniform(frm, to - 1))
    if v >= exclude: v += 1
    return v


AWAY = autoEnum()
HOME = autoEnum()


def enter_quarantine(t, duration, a: Agent, p: Population):
    a.quarantine = Quarantine(t + duration, p.quarantine_end_policy)
    p.agents.remove(a)
    p.quarantined.append(a)


def attempt_end_quarantine(t:SimulationTime, a: Agent, p: Population) -> None:
    if not a.quarantine.attempt_end(t, a):
        return
    # if a.state == INFECTED:
    #     print(a.disease)
    #     raise ValueError()
    p.quarantined.remove(a)
    p.agents.append(a)


def do_travel(t, a: Agent, frm: Population, to: Population, where):
    if to.test_on_entry and a.test_result(t): return
    if a.is_quarantined(t): return

    travel = Travel(t, np.random.uniform(2, 14), frm.id)

    if where is AWAY:
        a.travel = travel
    else:
        a.travel = None
    frm.agents.remove(a)
    to.agents.append(a)

    if to.entry_quarantine_duration:
        travel.duration += to.entry_quarantine_duration
        enter_quarantine(t, to.entry_quarantine_duration, a, to)


def step(wp: World, t: SimulationTime, dt):
    wn = copy.deepcopy(wp)
    for p in wn.pops:
        for a in p.agents:
            a._n_contacted_per_step = 0

    for pi, (pn, pp) in enumerate(zip(wn.pops, wp.pops)):

        for a in pn.quarantined[:]:
            if a.quarantine.should_end(t):
                attempt_end_quarantine(t, a, pn)
            elif a.state == INFECTED and a.should_recover(t):
                a.state = RECOVERED

        # This is equivalent to doing $contacts$ checks per person but is faster
        # exposure_chance = dt * wp.contacts * wp.transmission_prob * sum(int(a.is_infectious(t)) for a in pp.agents)/len(pp.agents)

        for a in pn.agents:
            if a.state == SUSCEPTIBLE:
                for i in map(int, np.random.uniform(0, len(pp.agents), wp.contacts)):
                    a._n_contacted_per_step += 1
                    if pp.agents[i].is_infectious(t) and np.random.uniform() < wp.transmission_prob * dt:
                        wp.disease.infect(t, a)
                        if wn.test_parameters:
                            a.disease.test_parameters = wn.test_parameters
                # if np.random.uniform() < exposure_chance:
                #     wp.disease.infect(t, a)
                # a._n_contacted_per_step += wp.contacts
            elif a.state == INFECTED:
                a._n_contacted_per_step += wp.contacts
                if a.should_recover(t):
                    a.state = RECOVERED
            elif a.state == RECOVERED:
                a._n_contacted_per_step += wp.contacts
                pass
            else:
                raise ValueError()

    for i, (pn, pp) in enumerate(zip(wn.pops, wp.pops)):
        for a in pn.agents[:]:
            if a.travel is None and np.random.uniform() < wp.travel_prob * dt:
                to_i = random_except(0, len(wn.pops), i)
                # pn.agents.remove(a)
                # wn.pops[random_except(0, len(wn.pops), i)].agents.append(a)
                do_travel(t, a, pn, wn.pops[to_i], AWAY)
            elif a.travel and a.travel.should_return(t):
                # pn.agents.remove(a)
                # wn.pops[a.travel.origin].agents.append(a)
                # a.travel = None
                do_travel(t, a, pn, wn.pops[a.travel.origin], HOME)

    return wn


def simulate(w:World, duration:float, dt:float, end_on_die=False):
    ws: list[World] = [w]
    T = np.arange(0, duration + dt, dt)
    for t in T[1:]:
        ws += [step(ws[-1], t, dt)]
        if end_on_die and all(a.state != INFECTED for p in ws[-1].pops for sp in (p.agents, p.quarantined) for a in sp):
            T = T[:len(ws)]
            break

    return T, ws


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


def get_results(w:World, outbreak_size:int, duration:float, dt:float) -> Results:
    w = deepcopy(w)
    w.outbreak(outbreak_size)

    T, ws = simulate(w, duration, 1, end_on_die=True)

    I = np.array([[len([a for a in p.agents if a.state == INFECTED]) for p in w.pops] for w in ws])
    QI = np.array([[len([a for a in p.quarantined if a.state == INFECTED]) for p in w.pops] for w in ws])
    I_total = I + QI

    return Results(
        time_of_epidemic_peak = float(T[np.argmax(I_total[:,1])]),
        epidemic_peak_size = float(np.max(I_total[:,1])),
    )