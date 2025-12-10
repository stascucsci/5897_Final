import matplotlib.axes
import numpy as np
from typing import Type
import scipy.stats
from util import *
from numpy.random import gamma, uniform, normal
from dataclasses import dataclass

@dataclass
class Test:
    sensitivity: float
    specificity: float


class Disease:
    R0 = None
    infection_duration_range = None
    typical_infection_duration = None
    peak_viral_load_range = None
    default_test_parameters = Test(1.0, 1.0)

    def __init__(self, t=0):
        self.time_of_infection     = t
        self.time_symptom_onset    = self.sample_time_symptom_onset()
        self.time_first_detectable = self.sample_time_first_detectable()
        self.time_of_peak          = self.sample_time_of_peak()
        self.time_last_detectable  = self.sample_time_last_detectable()
        self.infectious_threshold  = self.sample_infectious_threshold()
        self.detectable_threshold  = self.sample_detectable_threshold()
        self.peak_viral_load       = self.sample_peak_viral_load()
        self.test_parameters = self.default_test_parameters

    def sample_time_symptom_onset(self):    raise NotImplementedError()
    def sample_time_first_detectable(self): raise NotImplementedError()
    def sample_time_of_peak(self):          raise NotImplementedError()
    def sample_time_last_detectable(self):  raise NotImplementedError()
    def sample_infectious_threshold(self):  raise NotImplementedError()
    def sample_detectable_threshold(self):  raise NotImplementedError()
    def sample_peak_viral_load(self):       raise NotImplementedError()

    def viral_load(self, t):
        t -= self.time_of_infection
        v1 = (t - self.time_first_detectable) / (self.time_of_peak - self.time_first_detectable)
        v2 = 1 - (t - self.time_of_peak) / (self.time_last_detectable - self.time_of_peak)
        return max(0, min(v1, v2)) * (self.peak_viral_load - self.detectable_threshold) + self.detectable_threshold

    def infectiousness(self, t):
        return max(0, (max(0, self.viral_load(t) - self.infectious_threshold)) / (self.peak_viral_load - self.infectious_threshold))

    def is_infectious(self, t):
        return self.infectious_threshold <= self.viral_load(t)

    @property
    def time_last_infectious(self):
        if self.peak_viral_load <= self.infectious_threshold: return None
        return (self.peak_viral_load-self.infectious_threshold) * (self.time_last_detectable-self.time_of_peak) / (self.peak_viral_load-self.detectable_threshold) + self.time_of_peak

    def test_result(self, t):
        is_detectable = self.viral_load(t) > self.detectable_threshold
        if is_detectable:
            return uniform() < self.test_parameters.sensitivity
        else:
            return uniform() > self.test_parameters.specificity

    # def __str__(self):
    #     return

    @classmethod
    def infect(cls, t, a):
        d = cls(t)
        a.infect(d)


class Cov1(Disease):
    R0 = 2.55
    infection_duration_range = (20, 38)
    typical_infection_duration = sum(infection_duration_range) / 2
    peak_viral_load_range = (5.8, 8.5)

    def sample_time_symptom_onset(self):    return uniform(2, 10)
    def sample_time_first_detectable(self): return self.time_symptom_onset + uniform(0, 9)
    def sample_time_of_peak(self):          return self.time_symptom_onset + uniform(max(7, self.time_first_detectable), 14)
    def sample_time_last_detectable(self):  return self.time_symptom_onset + uniform(18, 28)
    def sample_infectious_threshold(self):  return 6.5
    def sample_detectable_threshold(self):  return 2.6
    def sample_peak_viral_load(self):       return uniform(*self.peak_viral_load_range)


# class Cov2_From_Paper(Disease):
#     R0 = 2.8
#     infection_duration_range = (2, 12)
#     typical_infection_duration = 5
#     peak_viral_load_range =(6.5, 8.5)
#
#     def sample_time_symptom_onset(self):    return None
#     def sample_time_first_detectable(self): return uniform(2.6, 3.8)
#     def sample_time_of_peak(self):          return self.time_first_detectable + gamma(2.3, 0.7)
#     def sample_time_last_detectable(self):  return self.time_of_peak + gamma(2.4, 0.3)
#     def sample_infectious_threshold(self):  return 5
#     def sample_detectable_threshold(self):  return 2.6666
#     def sample_peak_viral_load(self):       return normal(22.3, 4.2)


class Cov2(Disease):
    R0 = 2.8
    default_test_parameters = Test(65.3, 99.9) # Jegerlehner S, Suter-Riniker F, Jent P, Bittel P, Nagler M. Diagnostic accuracy of a SARS-CoV-2 rapid antigen test in real-life clinical settings. Int J Infect Dis. 2021 Aug;109:118-122. doi: 10.1016/j.ijid.2021.07.010. Epub 2021 Jul 7. PMID: 34242764; PMCID: PMC8260496.
    infection_duration_range = (2, 12)
    typical_infection_duration = 16
    peak_viral_load_range =(6.5, 8.5)

    def sample_time_symptom_onset(self):    return None
    def sample_time_first_detectable(self): return uniform(2.6, 3.8)
    def sample_time_of_peak(self):          return self.time_first_detectable + normal(3.3, 0.5)
    def sample_time_last_detectable(self):  return self.time_of_peak + normal(9.3, 1.3)
    def sample_infectious_threshold(self):  return 5
    def sample_detectable_threshold(self):  return 2.6666
    def sample_peak_viral_load(self):       return normal(7.5, 0.25)


class Flu(Disease):
    R0 = 1.26
    infection_duration_range = (3.5, 7.5)
    typical_infection_duration = sum(infection_duration_range) / 2
    peak_viral_load_range = (6, 8.5)

    def sample_time_symptom_onset(self):    return None
    def sample_time_first_detectable(self): return uniform(0.5, 1.5)
    def sample_time_of_peak(self):          return self.time_first_detectable + uniform(1, 3)
    def sample_time_last_detectable(self):  return self.time_of_peak + uniform(2, 3)
    def sample_infectious_threshold(self):  return 4
    def sample_detectable_threshold(self):  return 2.95
    def sample_peak_viral_load(self):       return uniform(*self.peak_viral_load_range)


def truncnorm(loc, scale, a_trunc, b_trunc):
    a, b = (a_trunc - loc) / scale, (b_trunc - loc) / scale
    return scipy.stats.truncnorm.rvs(a, b, loc, scale)


class Ebola(Disease):
    R0 = 1.8
    infection_duration_range = (3.5, 7.5)
    typical_infection_duration = sum(infection_duration_range) / 2
    peak_viral_load_range = (6.5, 9.2)

    def sample_time_symptom_onset(self):    return uniform(5, 13)
    def sample_time_first_detectable(self): return self.time_symptom_onset + uniform(0, 3)
    def sample_time_of_peak(self):          return self.time_symptom_onset + uniform(3, 6)
    def sample_time_last_detectable(self):  return self.time_symptom_onset + np.clip(normal(12.7, 3.8), 9, 16.5) # truncnorm(12.7, 3.8, 9, 16.5) but scipy.truncnorm is *very* slow
    def sample_infectious_threshold(self):  return 4
    def sample_detectable_threshold(self):  return 2.95
    def sample_peak_viral_load(self):       return uniform(*self.peak_viral_load_range)


def plot_disease_stats(D:Type[Disease], save=False):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(15, 5))
    axs:list[matplotlib.axes.Axes] = axs.flatten()

    ax = axs[0]

    plot_val_axi = 0
    def plot_val(v):
        title = v
        v = v.split(" ")[0]
        nonlocal plot_val_axi
        ax = axs[plot_val_axi]
        plot_val_axi += 1
        ax.hist([y for y in (getattr(D(), v) for _ in range(100000)) if y is not None], 100, density=True)
        ax.set_title(title)
    def plot_val_clear_unused():
        for ax in axs[plot_val_axi:]:
            plt.delaxes(ax)

    if D().time_symptom_onset is not None: plot_val("time_symptom_onset")
    plot_val("time_first_detectable")
    plot_val("time_of_peak")
    plot_val("time_last_detectable")
    plot_val("peak_viral_load")
    plot_val("time_last_infectious (derived)")
    plot_val_clear_unused()

    plt.suptitle(D.__name__, fontsize="xx-large")
    plt.tight_layout()

    if save:
        print(f"{D.__name__} done")
        savefig(f"disease_parameters_{D.__name__}")
    else:
        plt.show()

